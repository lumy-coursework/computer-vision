"""PSNR, SSIM, LPIPS pada wilayah mask dan seluruh citra."""
import numpy as np
from skimage.metrics import structural_similarity

_lpips_model = None


def psnr(truth, output, mask=None):
    error = (truth.astype(np.float64) - output.astype(np.float64)) ** 2
    if mask is not None:
        error = error[mask > 0]
    mse = error.mean()
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(truth, output, mask):
    """SSIM di wilayah mask dan di seluruh citra, dari satu peta SSIM yang sama."""
    mean, ssim_map = structural_similarity(truth, output, channel_axis=2, data_range=255, full=True)
    return float(ssim_map[mask > 0].mean()), float(mean)


def lpips_distance(truth, output, mask=None):
    """Makin kecil makin mirip. Untuk wilayah mask, citra di-crop ke bounding box mask."""
    global _lpips_model
    import lpips
    import torch

    if mask is not None:
        ys, xs = np.nonzero(mask)
        box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        truth, output = truth[box], output[box]
    if _lpips_model is None:
        _lpips_model = lpips.LPIPS(net="alex").to("cuda" if torch.cuda.is_available() else "cpu")

    def to_tensor(image):
        rgb = image[:, :, ::-1].copy()
        return torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 127.5 - 1

    device = next(_lpips_model.parameters()).device
    with torch.no_grad():
        return float(_lpips_model(to_tensor(truth).to(device), to_tensor(output).to(device)))


def evaluate(truth, output, mask):
    row = {}
    ssim_values = ssim(truth, output, mask)
    for region, region_mask, ssim_value in (("mask", mask, ssim_values[0]), ("full", None, ssim_values[1])):
        row[f"psnr_{region}"] = psnr(truth, output, region_mask)
        row[f"ssim_{region}"] = ssim_value
        row[f"lpips_{region}"] = lpips_distance(truth, output, region_mask)
    return row
