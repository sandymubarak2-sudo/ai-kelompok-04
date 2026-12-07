# L5 — Laporan Progres 2 (CP3, 10 Des) · Kelompok 4
Angka bersumber dari `python src/04_ambang_keyakinan.py` dan `python tests/uji_skenario.py`.

## 1. Ambang keyakinan (dipilih dari validasi)
Probabilitas diambil dari `cross_val_predict` 5-fold pada data latih (data uji tidak dipakai). Aturan: ambang terkecil dengan akurasi bagian otomatis ≥ 0,995 (galat rekap mahal; target 0,98 menghasilkan ambang 0,30 yang tidak bermakna karena akurasi tanpa reject sudah 0,98).

| Ambang | Coverage | Akurasi otomatis | Cek manual | Salah lolos |
|---|---|---|---|---|
| 0,50 | 98,9% | 98,5% | 1,1% | 21 |
| 0,70 | 96,6% | 99,1% | 3,4% | 12 |
| 0,80 (contoh panduan) | 94,8% | 99,4% | 5,2% | 8 |
| **0,85 (terpilih)** | **93,6%** | **99,6%** | **6,4%** | **5** |
| 0,90 | 91,7% | 99,6% | 8,3% | 5 |
| 0,95 | 88,4% | 99,9% | 11,6% | 1 |
| 0,99 | 77,7% | 100% | 22,3% | 0 |
Kurva: `results/ambang_keyakinan_kurva.png`. **Menjawab rumusan masalah 3:** 0,85 pada data validasi `load_digits`. Pada tulisan nyata ambang harus dikalibrasi ulang (lihat §3).

## 2. Aplikasi Flask
`python app/app.py` → http://127.0.0.1:5000 (unggah berkas atau gambar di kanvas). `POST /predict` → `digit`, `probabilitas`, `keyakinan`, `status`. `GET /log` menampilkan 100 log terakhir (SQLite `app/log.db`). Validasi: format selain PNG/JPG/JPEG → 400; bukan gambar valid → 400; gambar kosong → 422; >5 MB → 413.

## 3. Hasil 6 skenario uji: **4 dari 6 lulus** (target minimal)
| No | Skenario | Hasil |
|---|---|---|
| 1 | Digit jelas | ❌ digit 7 benar, tetapi keyakinan 0,60 → "perlu dicek manual" (seharusnya otomatis) |
| 2 | Digit ambigu | ❌ tumpukan 4+9 dibaca 4 dengan keyakinan 0,87 → lolos "otomatis" |
| 3 | Gambar kosong | ✅ HTTP 422 + pesan jelas |
| 4 | Format salah | ✅ .pdf dan .txt → 400 |
| 5 | Latar gelap | ✅ polaritas dideteksi otomatis, digit 7 terbaca (status ragu) |
| 6 | Log tersimpan | ✅ 5 unggahan → 5 baris |

**Analisis kegagalan.** Masukan memakai font tebal sintetis, bukan foto kertas. Digit font berada di luar distribusi `load_digits` sehingga keyakinan rendah pada benar (7→0,60) dan **tinggi pada salah** (font "1" → "2", keyakinan ≈ 1,0). Skenario 2 menunjukkan ambang dari validasi `load_digits` terlalu longgar untuk masukan ambigu. Ini sesuai inti proyek: kesenjangan data standar vs nyata. Skenario **tidak diubah agar lulus**; langkah lanjut: ulangi dengan foto nyata, tambah data nyata, kalibrasi ambang dari data nyata.

## 4. Hasil tulisan tangan sendiri (isi tim)
[isi dari `results/uji_tulisan_sendiri_asli.csv`: akurasi, pasangan tertukar, per-penulis; bandingkan praproses asli vs v2 dan ambang 0,85 pada data nyata (coverage & akurasi otomatis).]

## 5. Rencana 11–12 Des
Uji ulang skenario dengan foto nyata; evaluasi akhir sekali (`03 --final`); laporan Bab 3–5, slide, video, README, tag v1.0.
