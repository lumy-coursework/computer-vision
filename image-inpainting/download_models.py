"""Unduh bobot model pretrained: python download_models.py"""
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
LAMA_PATH = Path(__file__).parent / "models" / "big-lama.pt"
DIFFUSION_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"


def main():
    if not LAMA_PATH.exists():
        LAMA_PATH.parent.mkdir(exist_ok=True)
        torch.hub.download_url_to_file(LAMA_URL, str(LAMA_PATH))
    # hanya berkas fp16 yang dipakai; safety checker tidak diunduh
    snapshot_download(DIFFUSION_ID, allow_patterns=[
        "config.json", "safety_checker/config.json", "model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
        "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
    ])
    print("Semua bobot tersedia.")


if __name__ == "__main__":
    main()
