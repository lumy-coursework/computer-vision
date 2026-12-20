"""Reproduksi semua hasil dari data/raw/: python run_all.py"""
import platform
import random
import time

import cv2
import numpy as np
import torch

import ablation
import analyze
import survey
from dataset import OUT, RAW, list_photos, load, punch_hole, write_csv
from masks import RATIOS, square_mask
from methods import DEVICE, METHODS, SEED
from metrics import evaluate


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    photos = list_photos()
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
            masked = punch_hole(truth, mask)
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

    write_csv(OUT / "metrics.csv", rows)
    print(f"{len(rows)} baris disimpan ke {OUT / 'metrics.csv'}")

    analyze.main()
    survey.main()
    ablation.main()


if __name__ == "__main__":
    main()
