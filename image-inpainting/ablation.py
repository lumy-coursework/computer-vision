"""Ablation: pengaruh jumlah step diffusion terhadap kualitas dan waktu.

python ablation.py
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import FIGURES, TABLES, list_photos, load, punch_hole, write_csv
from masks import square_mask
from methods import diffusion
from metrics import evaluate

STEPS = (10, 20, 30, 50)
RATIO = 0.25
PANELS = (("psnr_mask", "PSNR di mask (dB), makin tinggi makin baik"),
          ("lpips_mask", "LPIPS di mask, makin rendah makin baik"),
          ("seconds", "Waktu per citra (detik)"))


def plot(summary):
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for axis, (key, title) in zip(axes, PANELS):
        values = [row[key] for row in summary]
        axis.plot(STEPS, values, color="#2a78d6", linewidth=2, marker="o", markersize=8)
        for step, value in zip(STEPS, values):
            axis.annotate(f"{value:.2f}" if key != "lpips_mask" else f"{value:.3f}", (step, value),
                          xytext=(0, 10), textcoords="offset points", ha="center", color="#0b0b0b",
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        axis.set_title(title, loc="left", fontsize=10, color="#0b0b0b")
        axis.set_xlabel("Jumlah step diffusion", color="#52514e")
        axis.set_xticks(STEPS)
        axis.margins(x=0.1, y=0.25)
        axis.grid(axis="y", color="#e1e0d9", linewidth=0.8)
        axis.tick_params(colors="#52514e", length=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#c3c2b7")
    figure.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "ablation_steps.png", dpi=160)
    plt.close(figure)


def main():
    photos = list_photos()
    rows = []
    for index, photo in enumerate(photos):
        truth = load(photo)
        mask = square_mask(*truth.shape[:2], RATIO)
        masked = punch_hole(truth, mask)
        if index == 0:
            diffusion(masked, mask, steps=STEPS[0])  # pemanasan, tidak diukur
        for steps in STEPS:
            start = time.perf_counter()
            output = diffusion(masked, mask, steps=steps)
            seconds = time.perf_counter() - start
            rows.append({"photo": photo.name, "steps": steps, **evaluate(truth, output, mask), "seconds": seconds})
    write_csv(TABLES / "ablation_per_photo.csv", rows)

    keys = [key for key in rows[0] if key not in ("photo", "steps")]
    summary = [{"steps": steps, **{key: float(np.mean([r[key] for r in rows if r["steps"] == steps])) for key in keys}}
               for steps in STEPS]
    write_csv(TABLES / "ablation.csv", summary)
    plot(summary)
    print(f"Ablation: {len(rows)} hasil, {len(photos)} foto, mask {RATIO:.0%}")


if __name__ == "__main__":
    main()
