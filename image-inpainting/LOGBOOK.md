# Logbook

| Tanggal | Yang dicoba | Hasil singkat | Keputusan berikutnya |
|---|---|---|---|
| 2026-12-15 | Menentukan penugasan NRP, menyiapkan kerangka proyek (dibantu AI) | Track I, kerangka jadi; LaMa dan diffusion belum ada | Tulis hipotesis, potret data |
| 2026-12-15 | Implementasi LaMa dan diffusion (dibantu AI), tes pada gambar bata sintetis | LaMa jalan. Diffusion menggambar bingkai: warna lubang tercampur saat resize, dan prompt kosong berhalusinasi di mask 40% | Mask model diperlebar, pakai prompt generik dengan guidance 7.5; potret data |
| 2026-12-21 | Menambah 10 foto asli, menjalankan `run_all.py` (3 metode, 3 luas mask, 90 hasil; dibantu AI) | LaMa pada masukan 1024 px menghasilkan gumpalan abu-abu di mask 25% dan 40%, termasuk di dinding polos | Samakan resolusi LaMa dengan diffusion (512 px), jalankan ulang; potret frame NRP |
