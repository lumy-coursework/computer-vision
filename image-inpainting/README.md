# Tugas CPMK 4 Visi Komputer: Image Inpainting

Nama: Syauqi Nabil Tasri  
NRP: 5054241040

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

Penjelasan lengkap proses dan hasilnya ada di `demo.ipynb` (jalankan setelah `run_all.py`).

Pada mask, putih berarti area yang dihapus. Mask yang ukurannya berbeda dari citra disesuaikan otomatis.

## Keluaran `run_all.py`

| Lokasi | Isi |
|---|---|
| `results/metrics.csv` | metrik tiap foto, luas mask, dan metode |
| `results/tables/` | rata-rata per metode, per kondisi, ablation, dan suara responden |
| `results/figures/` | grid perbandingan, potongan zoom, grafik ablation |
| `results/survey.html` | form penilaian responden |

Penilaian responden memakai Google Form dengan gambar dari `results/survey_images/` (susunan metode di balik huruf A, B, C diacak untuk tiap foto). Kunci huruf ke metode ada di `data/survey_key.csv`. Jawaban diunduh sebagai CSV ke `data/survey_responses.csv`, lalu dihitung oleh `survey.py`. Form HTML (`results/survey.html`, kode di `data/survey_responses.txt`) tetap tersedia sebagai cadangan.

## Hasil singkat

Rata-rata 10 foto di wilayah mask. Tiga angka berurutan untuk mask 10%, 25%, dan 40%.

| Metode | PSNR (dB) ↑ | LPIPS ↓ | Detik per citra ↓ | Perangkat | Suara (dari 60) |
|---|---|---|---|---|---|
| Telea | 16,51 / 15,66 / 14,12 | 0,793 / 0,771 / 0,754 | 0,08 / 0,20 / 0,28 | CPU | 0 |
| LaMa | 18,39 / 18,94 / 17,65 | 0,528 / 0,534 / 0,540 | 0,10 / 0,10 / 0,10 | GPU RTX 4050 Laptop | 21 |
| Diffusion | 17,47 / 17,56 / 17,18 | 0,486 / 0,511 / 0,523 | 3,78 / 3,79 / 3,78 | GPU RTX 4050 Laptop | 39 |

LaMa paling dekat dengan foto asli, sedangkan diffusion paling realistis menurut LPIPS dan responden. Kasus gagal dan perbandingan hipotesis dengan hasil ada di `demo.ipynb`.

## Model

- LaMa: `big-lama.pt` (TorchScript) dari rilis `enesmsahin/simple-lama-inpainting`.
- Diffusion: `stable-diffusion-v1-5/stable-diffusion-inpainting` (fp16), safety checker dimatikan.
- Prompt dan negative prompt diffusion sama untuk semua foto (lihat `methods.py`).

## Data

Foto asli ada di `data/raw/`. Penamaan: `foto01.jpg` dan frame NRP pendampingnya `foto01_nrp.jpg`.

Foto utama dipotret pada 21 Desember 2026 dan frame NRP pada 23 Desember 2026. Kamera ponsel saya agak bermasalah, jadi foto yang akan diuji didahulukan dan frame NRP ditunda.

Catatan frame NRP:

- `foto04_nrp.jpg`: pemotretan frame NRP tertunda karena kamera ponsel bermasalah. Saat dipotret, pizzanya sudah habis dimakan dan kotaknya sudah dibuang, jadi frame ini hanya menunjukkan kertas NRP di lokasi yang sama.
- `foto05_nrp.jpg` dan `foto08_nrp.jpg`: hitam sebagian karena masalah kamera tersebut.

Waktu dan perangkat pemotretan setiap foto bisa diperiksa lewat EXIF.

## Izin foto

Tidak ada orang di foto. Semua foto dipotret sendiri. Pada frame NRP hanya terlihat tangan yang memegang kertas.

## Etika

Diffusion mengarang isi baru, jadi hasilnya bukan bukti kejadian. Foto hasil suntingan perlu diberi keterangan.

## Referensi

- Telea (2004). An Image Inpainting Technique Based on the Fast Marching Method.
- Suvorov dkk. (2022). Resolution-robust Large Mask Inpainting with Fourier Convolutions.
- Rombach dkk. (2022). High-Resolution Image Synthesis with Latent Diffusion Models.
- Zhang dkk. (2018). The Unreasonable Effectiveness of Deep Features as a Perceptual Metric.
