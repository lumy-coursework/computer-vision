"""Tabel ringkasan, grid perbandingan, dan potongan zoom dari folder results/.

python analyze.py   (jalankan setelah run_all.py)
"""
import csv

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import FIGURES, OUT, TABLES, list_photos, load, write_csv
from masks import RATIOS, square_mask

METHOD_NAMES = ("telea", "lama", "diffusion")
COLUMNS = ("input", *METHOD_NAMES, "acuan")
METRICS = ("psnr_mask", "ssim_mask", "lpips_mask", "psnr_full", "ssim_full", "lpips_full", "seconds")
ZOOM = 200  # sisi potongan zoom dalam piksel
# foto lain (teks dan objek) tetap masuk rata-rata "semua"
CONDITIONS = {
    "mulus": ("foto09",),
    "tekstur acak": ("foto04",),
    "pola berulang": ("foto02", "foto03"),
    "struktur": ("foto05", "foto06", "foto10"),
}


def summarize(rows, photos=None):
    """Rata-rata metrik per luas mask dan metode."""
    summary = []
    for ratio in RATIOS:
        for method in METHOD_NAMES:
            group = [r for r in rows if float(r["ratio"]) == ratio and r["method"] == method
                     and (photos is None or r["photo"].split(".")[0] in photos)]
            if group:
                summary.append({"ratio": ratio, "method": method, "photos": len(group),
                                **{key: round(float(np.mean([float(r[key]) for r in group])), 4) for key in METRICS}})
    return summary


def zoom_window(truth, mask):
    """Jendela di batas mask yang paling banyak detailnya (deviasi standar terbesar)."""
    ys, xs = np.nonzero(mask)
    gray = cv2.cvtColor(truth, cv2.COLOR_BGR2GRAY)
    best = None
    for y in (ys.min(), (ys.min() + ys.max()) // 2, ys.max()):
        for x in (xs.min(), (xs.min() + xs.max()) // 2, xs.max()):
            top = int(np.clip(y - ZOOM // 2, 0, mask.shape[0] - ZOOM))
            left = int(np.clip(x - ZOOM // 2, 0, mask.shape[1] - ZOOM))
            window = (slice(top, top + ZOOM), slice(left, left + ZOOM))
            on_border = 0 < mask[window].mean() < 255
            if on_border and (best is None or gray[window].std() > best[0]):
                best = (gray[window].std(), window)
    return best[1]


def save_grid(path, cells):
    figure, axes = plt.subplots(len(RATIOS), len(COLUMNS), figsize=(2.6 * len(COLUMNS), 2.7 * len(RATIOS)))
    for row, ratio in enumerate(RATIOS):
        for column, name in enumerate(COLUMNS):
            axis = axes[row, column]
            axis.imshow(cv2.cvtColor(cells[ratio][name], cv2.COLOR_BGR2RGB))
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title({"input": "Masukan", "telea": "Telea", "lama": "LaMa",
                                "diffusion": "Diffusion", "acuan": "Acuan"}[name])
            if column == 0:
                axis.set_ylabel(f"Mask {ratio:.0%}")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main():
    with open(OUT / "metrics.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    write_csv(TABLES / "summary.csv", summarize(rows))
    write_csv(TABLES / "summary_by_condition.csv",
              [{"condition": name, **row} for name, photos in CONDITIONS.items() for row in summarize(rows, photos)])

    FIGURES.mkdir(parents=True, exist_ok=True)
    photos = list_photos()
    for photo in photos:
        truth = load(photo)
        full, zoomed = {}, {}
        for ratio in RATIOS:
            tag = f"{photo.stem}_{int(ratio * 100)}"
            full[ratio] = {name: cv2.imread(str(OUT / f"{tag}_{name}.png")) for name in COLUMNS[:-1]}
            full[ratio]["acuan"] = truth
            window = zoom_window(truth, square_mask(*truth.shape[:2], ratio))
            zoomed[ratio] = {name: image[window] for name, image in full[ratio].items()}
        save_grid(FIGURES / f"{photo.stem}_grid.png", full)
        save_grid(FIGURES / f"{photo.stem}_zoom.png", zoomed)
    print(f"Tabel di {TABLES}/, {2 * len(photos)} gambar di {FIGURES}/")


if __name__ == "__main__":
    main()
