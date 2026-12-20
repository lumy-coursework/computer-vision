"""Metode inpainting. Semua menerima (citra BGR uint8, mask uint8) dan mengembalikan citra BGR uint8."""
from functools import lru_cache

import cv2
import numpy as np
import torch

from download_models import DIFFUSION_ID, LAMA_PATH

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 40
LAMA_SHORT_SIDE = 512  # sama dengan diffusion; di 1024 px LaMa gagal mengisi lubang besar
DIFFUSION_SHORT_SIDE = 512  # resolusi latih Stable Diffusion 1.5
# prompt generik yang sama untuk semua foto; tanpa ini model sering menggambar objek baru di mask besar
PROMPT = "background, seamless texture, photograph"
NEGATIVE_PROMPT = "painting, picture frame, poster, sign, text, object"


def composite(image, output, mask):
    """Pakai hasil model hanya di dalam mask; piksel lain tetap asli."""
    return np.where(mask[:, :, None] > 0, output, image)


def resize_pair(image, mask, size):
    """Resize citra dan mask ke size = (lebar, tinggi) untuk masukan model.

    Saat resize, warna di dalam lubang ikut tercampur ke piksel tepi di luar mask.
    Mask dibuat sedikit lebih lebar supaya piksel tercemar itu ikut dianggap hilang.
    """
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    coverage = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    small_mask = np.where(coverage > 0, 255, 0).astype(np.uint8)
    return small, cv2.dilate(small_mask, np.ones((3, 3), np.uint8))


def telea(image, mask, radius=3):
    """Baseline klasik: cv2.inpaint metode Telea (fast marching)."""
    return cv2.inpaint(image, mask, radius, cv2.INPAINT_TELEA)


@lru_cache(maxsize=None)
def load_lama():
    if not LAMA_PATH.exists():
        raise FileNotFoundError("Bobot LaMa belum ada. Jalankan: python download_models.py")
    return torch.jit.load(str(LAMA_PATH), map_location=DEVICE).eval()


def lama(image, mask):
    """Baseline deep learning: LaMa pretrained (Fast Fourier Convolution)."""
    height, width = mask.shape
    scale = min(1.0, LAMA_SHORT_SIDE / min(height, width))
    small, small_mask = image, mask
    if scale < 1:
        small, small_mask = resize_pair(image, mask, (round(width * scale), round(height * scale)))
    h, w = small_mask.shape
    pad = ((0, -h % 8), (0, -w % 8))  # sisi harus kelipatan 8

    rgb = np.pad(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), (*pad, (0, 0)), mode="symmetric")
    hole = np.pad(small_mask, pad, mode="symmetric") > 0
    image_tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float().to(DEVICE) / 255
    mask_tensor = torch.from_numpy(hole)[None, None].float().to(DEVICE)
    with torch.inference_mode():
        result = load_lama()(image_tensor, mask_tensor)[0]

    result = (result.permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()[:h, :w]
    result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    result = cv2.resize(result, (width, height), interpolation=cv2.INTER_CUBIC)
    return composite(image, result, mask)


@lru_cache(maxsize=None)
def load_diffusion():
    from diffusers import StableDiffusionInpaintPipeline

    cuda = DEVICE == "cuda"
    try:
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            DIFFUSION_ID, variant="fp16", torch_dtype=torch.float16 if cuda else torch.float32,
            safety_checker=None, requires_safety_checker=False, local_files_only=True)
    except OSError as error:
        raise FileNotFoundError("Bobot diffusion belum ada. Jalankan: python download_models.py") from error
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(DEVICE)


def diffusion(image, mask, steps=30, guidance=7.5, prompt=PROMPT, seed=SEED):
    """Model deep kedua (D2 mod 3 = 1): Stable Diffusion 1.5 inpainting.

    guidance = bobot classifier-free guidance; <= 1 berarti prompt nyaris tidak berpengaruh.
    """
    from PIL import Image

    height, width = mask.shape
    scale = DIFFUSION_SHORT_SIDE / min(height, width)
    w, h = (round(side * scale / 8) * 8 for side in (width, height))
    small, small_mask = resize_pair(image, mask, (w, h))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    result = load_diffusion()(
        prompt=prompt, negative_prompt=NEGATIVE_PROMPT, image=Image.fromarray(rgb), mask_image=Image.fromarray(small_mask),
        height=h, width=w, num_inference_steps=steps, guidance_scale=guidance,
        generator=torch.Generator(DEVICE).manual_seed(seed),
    ).images[0]

    result = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
    result = cv2.resize(result, (width, height), interpolation=cv2.INTER_CUBIC)
    return composite(image, result, mask)


METHODS = {"telea": telea, "lama": lama, "diffusion": diffusion}
