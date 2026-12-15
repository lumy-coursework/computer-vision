"""Reproduksi semua hasil dari data/raw/: python run_all.py"""
import csv
import platform
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from masks import RATIOS, square_mask
from methods import DEVICE, METHODS, SEED
from metrics import evaluate

MAX_SIDE = 1024
RAW = Path("data/raw")
OUT = Path("results")


def load(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # orientasi EXIF diterapkan otomatis
    if image is None:
        raise ValueError(f"Tidak bisa membaca {path}")
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    photos = sorted(p for p in RAW.glob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.stem.endswith("_nrp"))
    if not photos:
        print(f"Belum ada foto di {RAW}/")
        return

    OUT.mkdir(exist_ok=True)
    cpu = platform.processor()
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else cpu

    # pemanasan: muat model sekali agar waktunya tidak ikut terukur
    warmup = load(photos[0])
    for method in METHODS.values():
        for _ in range(2):  # TorchScript (LaMa) baru optimal setelah panggilan kedua
            method(warmup, square_mask(*warmup.shape[:2], RATIOS[0]))

    rows = []
    for photo in photos:
        truth = load(photo)
        for ratio in RATIOS:
            mask = square_mask(*truth.shape[:2], ratio)
            tag = f"{photo.stem}_{int(ratio * 100)}"
            masked = truth.copy()
            masked[mask > 0] = 255
            cv2.imwrite(str(OUT / f"{tag}_input.png"), masked)
            cv2.imwrite(str(OUT / f"{tag}_mask.png"), mask)
            for name, method in METHODS.items():
                start = time.perf_counter()
                # metode hanya menerima citra berlubang, bukan citra asli
                output = method(masked, mask)
                seconds = time.perf_counter() - start
                cv2.imwrite(str(OUT / f"{tag}_{name}.png"), output)
                rows.append({"photo": photo.name, "ratio": ratio, "method": name,
                             **evaluate(truth, output, mask),
                             "seconds": seconds, "device": cpu if name == "telea" else gpu})

    with open(OUT / "metrics.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} baris disimpan ke {OUT / 'metrics.csv'}")


if __name__ == "__main__":
    main()
