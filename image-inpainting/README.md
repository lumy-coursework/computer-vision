# Tugas CPMK 4 Visi Komputer: Image Inpainting

Nama: (isi)  
NRP: (isi)

## Penugasan NRP (3 digit terakhir 040)

| Digit | Nilai | Aturan | Hasil |
|---|---|---|---|
| D1 | 0 | genap | Track I: Inpainting |
| D2 | 4 | 4 mod 3 = 1 | Model deep inpainting kedua |
| D3 | 0 | 0 mod 3 = 0 | Mask persegi 10%, 25%, 40% |

Metode: Telea (`cv2.inpaint`), LaMa pretrained, diffusion inpainting.

## Cara menjalankan

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_models.py
python run_all.py
python inpaint.py --image foto.jpg --mask mask.png --method telea
python inpaint.py --image foto.jpg --mask mask.png --method diffusion --steps 20 --guidance 4
```

## Keluaran `run_all.py`

| Lokasi | Isi |
|---|---|
| `results/metrics.csv` | metrik tiap foto, luas mask, dan metode |
| `results/tables/` | rata-rata per metode, per kondisi, ablation, dan suara responden |
| `results/figures/` | grid perbandingan, potongan zoom, grafik ablation |
| `results/survey.html` | form penilaian responden |

Penilaian responden memakai Google Form dengan gambar dari `results/survey_images/` (susunan metode di balik huruf A, B, C diacak untuk tiap foto). Kunci huruf ke metode ada di `data/survey_key.csv`. Jawaban diunduh sebagai CSV ke `data/survey_responses.csv`, lalu dihitung oleh `survey.py`. Form HTML (`results/survey.html`, kode di `data/survey_responses.txt`) tetap tersedia sebagai cadangan.

## Model

- LaMa: `big-lama.pt` (TorchScript) dari rilis `enesmsahin/simple-lama-inpainting`.
- Diffusion: `stable-diffusion-v1-5/stable-diffusion-inpainting` (fp16), safety checker dimatikan.
- Prompt dan negative prompt diffusion sama untuk semua foto (lihat `methods.py`).

## Data

Foto asli ada di `data/raw/`. Penamaan: `foto01.jpg` dan frame NRP pendampingnya `foto01_nrp.jpg`.

## Izin foto

(isi: pernyataan izin orang yang muncul di foto, atau "tidak ada orang di foto")
