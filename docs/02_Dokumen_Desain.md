# L2 — Dokumen Desain & Rencana Eksperimen · Kelompok 4

## 1. Arsitektur sistem
```
 foto digit ──► praproses (gray → polaritas → threshold → crop → persegi → 8×8, skala 0–16)
            ──► Pipeline(StandardScaler → MLP) ──► predict_proba
            ──► keyakinan = max(proba)
                 ├─ ≥ ambang  → status "otomatis"
                 └─ < ambang  → status "perlu dicek manual"
            ──► log SQLite (waktu, prediksi, keyakinan, status)   [Flask /predict, 9 Des]
```

## 2. Struktur repository
```
ai-kelompok-04/
├── src/ utils.py · praproses_k4.py · augmentasi.py · 01_cv_empat_model.py · 02_uji_tulisan_sendiri.py
│        03_tuning_augmentasi.py · buat_data_demo.py · siapkan_metadata.py
├── data_tulisan_tangan/ foto/<0-9>/ · metadata.csv · PANDUAN_PENGUMPULAN.md
├── results/  (tabel & gambar hasil)    ├── models/  ├── docs/
└── jalankan_semua.py · requirements.txt · README.md
```

## 3. Data
- `load_digits`: 1.797 citra 8×8, split 80/20 stratified, `random_state=42` → 1.437 latih / 360 uji.
- Tulisan sendiri: ≥ 100 citra, ≥ 10 penulis (P01–P10), ≥ 10 per digit; hanya sebagai **data uji eksternal** (tidak untuk melatih), dilaporkan terpisah.

## 4. Rencana eksperimen
| # | Eksperimen | Data | Metrik | Skrip |
|---|---|---|---|---|
| E1 | Baseline, LogReg, MLP(32), RF — 5-fold CV | latih | accuracy, macro F1 (mean±std) | `01` |
| E2 | Confusion matrix + contoh salah + pasangan tertukar | uji (referensi awal) | – | `01` |
| E3 | Uji model E1 pada tulisan sendiri; per penulis & per digit | tulisan sendiri | akurasi, macro F1 | `02` |
| E4 | Tuning MLP (GridSearchCV: hidden, alpha, lr) | latih (CV) | macro F1 | `03` |
| E5 | Augmentasi (geser 1 px ×4, rotasi ±10°) hanya di fold latih | latih (CV) | macro F1 | `03` |
| E6 | Perbaikan praproses v2 (Otsu, polaritas otomatis, ketebalan adaptif) | tulisan sendiri | akurasi | `02` |
| E7 | Ambang keyakinan dari validasi (`cross_val_predict` proba); kurva coverage vs akurasi | latih (CV) | coverage, akurasi otomatis | 8 Des |
| E8 | Evaluasi akhir sekali pada uji + tulisan sendiri | uji | target L10 panduan | `03 --final` |

## 5. Pencegahan kebocoran data
Scaling di dalam `Pipeline`; augmentasi hanya pada fold latih; pemilihan hyperparameter & ambang hanya dari CV data latih; data uji dipakai sekali (`--final`); data tulisan sendiri tidak dipakai melatih/memilih model.

## 6. Spesifikasi API (disiapkan untuk 9 Des)
`POST /predict` (multipart `file`) → `{digit, probabilitas[10], keyakinan, status}`; 400 untuk format selain png/jpg/jpeg; pesan jelas untuk gambar kosong; tabel SQLite `log(id, waktu, prediksi, keyakinan, status)`.

## 7. Pembagian tugas
Sesuai panduan §5; penanggung jawab tiap luaran tercantum di Kanban (`03_Kanban_dan_Logbook.md`).
