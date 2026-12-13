# Kelompok 4 — Klasifikasi Citra Digit Tulisan Tangan untuk Digitalisasi Formulir
Artificial Intelligence · S1 Informatika · Universitas Negeri Padang · Dr. Yeka Hendriyani, S.Kom., M.Kom

**Status: versi akhir, 12 Desember 2026 (tag v1.0 diberikan setelah semua luaran lengkap).** Pipeline lengkap: CV empat model, tuning MLP, augmentasi, praproses v3,
ambang keyakinan (reject option), aplikasi Flask + log SQLite, 6 skenario uji, model card, dan kajian risiko.

## Hasil ringkas
| Indikator (panduan) | Hasil | Target minimal |
|---|---|---|
| Macro F1 `load_digits` (data uji, sekali) | **0,980** (akurasi 0,981) | ≥ 0,95 ✅ |
| Akurasi pada 100 tulisan sendiri (10 penulis) | **0,55** (praproses v3; v2 hanya 0,10) | ≥ 0,70 ❌ |
| Akurasi bagian otomatis, ambang 0,85, tulisan nyata | **0,61** (coverage 74%) | ≥ 0,90 ❌ |
| Skenario uji aplikasi | **5 dari 6** lulus | 4 dari 6 ✅ |

Pada `load_digits` model sangat akurat, tetapi pada tulisan nyata kinerjanya belum memenuhi target; analisis penyebab
(domain shift, kesalahan sistematis "0" → "4", keyakinan tinggi pada prediksi salah) ada di `docs/08_Laporan_Progres_2.md`
dan `docs/06_Model_Card.md`. **Pada kinerja saat ini semua hasil prediksi harus diverifikasi manusia.**

## Logbook & Manajemen Proyek
- **Repositori GitHub:** https://github.com/sandymubarak2-sudo/ai-kelompok-04
- **Papan Trello (Logbook & Kanban):** [AI Kelompok 4 - Klasifikasi Digit](https://trello.com/b/D5HgdEmH/ai-kelompok-4-klasifikasi-digit)
- **Tim Kelompok 4:**
  - **Sandy Mubarak (25343156)** — Project Manager / Dokumentasi
  - **Vinto Fahrul Nugraha (25343159)** — Data Engineer
  - **Rifky Ahmad Saputra (25343155)** — Model Engineer
  - **Wahyu Eby Kurniadi (25343179)** — App & Integration Engineer

## Struktur
| Folder / berkas | Isi |
|---|---|
| `src/01_cv_empat_model.py` | 5-fold CV Baseline, LogReg, MLP, Random Forest; confusion matrix; contoh salah |
| `src/02_uji_tulisan_sendiri.py` | Uji pada tulisan sendiri (praproses asli, v2, v3) |
| `src/03_tuning_augmentasi.py` | GridSearchCV MLP + augmentasi (hanya fold latih); `--final` = evaluasi data uji, **sekali** |
| `src/04_ambang_keyakinan.py` | Ambang keyakinan dari validasi; menyimpan `models/model_final.joblib` dan `konfigurasi.json` |
| `src/05_analisis_tulisan_nyata.py` | Laporan ambang, per penulis, per digit, dan tabel salah-lolos pada tulisan nyata |
| `src/praproses_k4.py` | Praproses foto → 8×8: versi asli panduan, v2, dan **v3** (dipakai aplikasi) |
| `src/cek_satu_foto.py` | Cek prediksi, keyakinan, dan status satu atau beberapa foto |
| `app/` | Aplikasi Flask (`app.py`, `templates/index.html`) dan log SQLite `log.db` |
| `tests/` | `uji_skenario.py` (6 skenario), `uji_ketahanan.py` (12 uji masukan buruk), `uji_pemisahan_data.py` |
| `data_tulisan_tangan/` | Hasil crop digit per folder `foto/<0-9>/` dan `metadata.csv` (kode penulis anonim) |
| `docs/`, `results/` | Dokumen (charter, desain, model card, kajian risiko, laporan progres) dan hasil eksperimen |

## Menjalankan
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python jalankan_semua.py               # 01 -> 02 -> 03 -> 04 -> 05 + tes (±5 menit)
python app/app.py                      # buka http://127.0.0.1:5000
python src/cek_satu_foto.py foto.png   # cek keyakinan satu foto
```
Langkah per skrip: `python src/01_cv_empat_model.py` (±10 detik), `python src/03_tuning_augmentasi.py` (±2–4 menit),
`python src/04_ambang_keyakinan.py` (±10 detik; butuh keluaran 03), `python tests/uji_skenario.py`.
`python src/03_tuning_augmentasi.py --final` sengaja **tidak** ada di `jalankan_semua.py` (data uji hanya boleh dipakai sekali).

## Aturan metodologi
Scaling di dalam `Pipeline` · augmentasi hanya pada fold latih · hyperparameter dan ambang dipilih dari CV data latih ·
data uji `load_digits` dipakai satu kali · digit tulisan sendiri **khusus uji** (tidak melatih dan tidak memilih model;
dibuktikan oleh `tests/uji_pemisahan_data.py`).

## Privasi
Hanya crop area digit dengan kode penulis anonim (P01–P10) yang disimpan di repo. Foto asli dan pemetaan nama berkas ke
penulis **tidak** disimpan di repo (`.gitignore`). Log aplikasi hanya berisi waktu, prediksi, keyakinan, status, sumber,
dan peringatan; gambar tidak disimpan.