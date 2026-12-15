# Hipotesis

Tanggal: 2026-12-15

Metode yang dibandingkan: Telea, LaMa, dan diffusion (Stable Diffusion inpainting).

## H1. Permukaan mulus

Saya menduga Telea unggul dibanding LaMa dan diffusion menurut PSNR dan SSIM di wilayah mask, pada mask 10%, 25%, dan 40%.

Alasan: Telea mengisi lubang dari rata-rata berbobot piksel tepi, sehingga cocok untuk permukaan tanpa banyak detail. Diffusion berisiko menambahkan detail yang tidak ada di foto asli.

## H2. Tekstur acak

Saya menduga diffusion unggul menurut LPIPS dan penilaian mata.

Alasan: diffusion membangkitkan detail baru dari noise. Telea cenderung menghasilkan area buram dan LaMa bisa menghaluskan tekstur yang tidak beraturan.

## H3. Pola berulang

Saya menduga diffusion unggul menurut LPIPS dan penilaian mata.

Alasan: diffusion bisa membentuk ulang detail pola dari konteks di sekitar mask. Telea tidak bisa menyusun pola.

## H4. Garis atau struktur

Saya menduga diffusion unggul menurut LPIPS dan penilaian mata dalam menyambung garis yang terpotong.

Alasan: diffusion membangkitkan isi dengan memperhatikan konteks sekitar, sedangkan Telea hanya merambatkan warna tepi.
