# L4 — Laporan Progres 1 · Kelompok 4
Semua angka di bagian A dihasilkan oleh `python src/01_cv_empat_model.py` dan `python src/03_tuning_augmentasi.py`
(scikit-learn 1.9.1, `random_state=42`). Bagian B **wajib diisi tim** setelah data tulisan tangan asli terkumpul.

## A. Hasil pada `load_digits`
### A.1 Tabel 5-fold CV (data latih, 1.437 citra)
| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline (most_frequent) | 0,101 ± 0,000 | 0,018 ± 0,000 |
| Logistic Regression | 0,968 ± 0,007 | 0,968 ± 0,007 |
| MLP (32 neuron) | 0,974 ± 0,008 | 0,974 ± 0,008 |
| Random Forest | 0,976 ± 0,010 | 0,976 ± 0,010 |

Ketiga model nyata hampir setara (selisih < 1 std) → perbedaan antar model kecil; Baseline mengonfirmasi tidak ada kelas dominan (±10%).

### A.2 MLP pada data uji (referensi awal, 360 citra)
Accuracy 0,981 · Macro F1 0,980 · salah 7 dari 360 (sama dengan acuan panduan). Kelas terlemah: digit 1 (precision 0,92), 8 (F1 0,94), 6 (F1 0,96).
Pasangan tertukar (benar→prediksi): 8→1 (2×), 1→8, 6→8, 3→2, 6→1 (masing-masing 1×). **Jumlahnya terlalu kecil (7 galat) untuk menyimpulkan pola;** analisis pasangan yang lebih kuat memakai galat CV dan data tulisan sendiri.
Gambar: `results/analisis_kesalahan.png`.

### A.3 Awal tuning & augmentasi (CV data latih; data uji belum disentuh)
| Konfigurasi | Accuracy CV | Macro F1 CV |
|---|---|---|
| MLP awal (32) | 0,9736 | 0,9736 |
| MLP awal + augmentasi | 0,9652 | 0,9652 |
| MLP tuning (hidden 64, α=1e-3, lr=1e-3) | 0,9805 | 0,9806 |
| MLP tuning + augmentasi | 0,9791 | 0,9791 |

Temuan: tuning menaikkan macro F1 CV ≈ +0,007 (masih dalam kisaran 1 std fold, jadi perlu hati-hati menyebutnya "pasti lebih baik").
Augmentasi **tidak** menaikkan skor CV pada `load_digits` (−0,008 s.d. −0,009) — wajar, karena CV mengukur data yang distribusinya sama dengan data latih.
Manfaat augmentasi (ketahanan terhadap geseran/rotasi) justru harus diuji pada **tulisan sendiri** → lihat B.

## B. Hasil pada tulisan tangan sendiri (ISI SETELAH DATA ASLI TERKUMPUL)
Jalankan: `python src/siapkan_metadata.py` lalu `python src/02_uji_tulisan_sendiri.py`.
| Item | Nilai |
|---|---|
| Jumlah citra / penulis / min. per digit | [isi] / [isi] / [isi] |
| Akurasi MLP (praproses asli) | [isi] |
| Akurasi MLP (praproses v2) | [isi] |
| Akurasi MLP tuning + augmentasi | [isi] |
| Pasangan tertukar terbanyak | [isi] |
| Penulis dengan akurasi terendah | [isi] |
Berkas: `results/uji_tulisan_sendiri_asli.csv`, `.png`, `periksa_visual_8x8_asli.png`.

> **Catatan jujur:** skrip diuji dengan *data demo* digit font komputer (`buat_data_demo.py`), hanya untuk memastikan kode berjalan
> (MLP ±0,6 akurasi pada demo). Angka itu **bukan hasil penelitian** dan tidak boleh dikutip sebagai akurasi tulisan tangan.

## C. Kendala & rencana 8–9 Des
- Praproses: bandingkan versi asli vs v2 (Otsu, polaritas otomatis, ketebalan adaptif) pada data asli; pilih berdasarkan bukti.
- Ambang keyakinan: pilih dari CV (`cross_val_predict`), laporkan kurva coverage vs akurasi bagian otomatis.
- Flask `/predict` + log SQLite (9 Des).
