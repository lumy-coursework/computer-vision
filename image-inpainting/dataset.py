"""Membaca foto dan membuat masukan berlubang; dipakai semua skrip eksperimen."""
import csv
from pathlib import Path

import cv2

MAX_SIDE = 1024
RAW = Path("data/raw")
OUT = Path("results")
FIGURES = OUT / "figures"
TABLES = OUT / "tables"


def list_photos():
    """Semua foto di data/raw/ kecuali frame pendamping berakhiran _nrp."""
    return sorted(p for p in RAW.glob("*")
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.stem.endswith("_nrp"))


def load(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # orientasi EXIF diterapkan otomatis
    if image is None:
        raise ValueError(f"Tidak bisa membaca {path}")
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def punch_hole(image, mask):
    """Hapus isi mask, supaya metode tidak pernah melihat piksel aslinya."""
    masked = image.copy()
    masked[mask > 0] = 255
    return masked


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
