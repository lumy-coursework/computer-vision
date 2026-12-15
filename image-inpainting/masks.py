"""Mask persegi (D3 = 0): luas mask = rasio tertentu dari luas citra."""
import numpy as np

RATIOS = (0.10, 0.25, 0.40)


def square_mask(height, width, ratio):
    """Mask uint8 (255 = area hilang), persegi di tengah citra."""
    side = int(round((ratio * height * width) ** 0.5))
    if side > min(height, width):
        raise ValueError(f"Persegi {side}px tidak muat pada citra {width}x{height}")
    top = (height - side) // 2
    left = (width - side) // 2
    mask = np.zeros((height, width), np.uint8)
    mask[top:top + side, left:left + side] = 255
    return mask
