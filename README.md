# Kelompok 4 — Klasifikasi Citra Digit Tulisan Tangan untuk Digitalisasi Formulir
Artificial Intelligence · S1 Informatika · Universitas Negeri Padang · Dr. Yeka Hendriyani, S.Kom., M.Kom

**Status: Progres hingga CP2 (7 Desember 2026).** Sudah ada: Charter, desain, Kanban/logbook, CV 4 model, confusion matrix,
alat uji tulisan sendiri, tuning MLP, augmentasi, praproses v2. **Belum:** ambang keyakinan (8 Des), Flask + SQLite (9 Des),
model card & kajian risiko (10 Des), 6 skenario uji, laporan akhir.

## Menjalankan
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/01_cv_empat_model.py        # ±10 detik: tabel CV, confusion matrix, contoh salah
python src/03_tuning_augmentasi.py     # ±3–4 menit: GridSearchCV + augmentasi + tabel sebelum-sesudah
python jalankan_semua.py               # semua sekaligus
```
Hasil ada di `results/`, model di `models/`.

## Menguji tulisan tangan sendiri
1. Baca `data_tulisan_tangan/PANDUAN_PENGUMPULAN.md`, kumpulkan ≥ 100 digit dari ≥ 10 penulis ke `data_tulisan_tangan/foto/<digit>/`.
2. `python src/siapkan_metadata.py`
3. `python src/02_uji_tulisan_sendiri.py`

Coba dulu tanpa data asli: `python src/buat_data_demo.py && python src/02_uji_tulisan_sendiri.py --folder data_tulisan_tangan/demo`
(**data demo = font komputer, bukan tulisan tangan; jangan dilaporkan sebagai hasil**).

## Aturan metodologi
Scaling di dalam Pipeline · augmentasi hanya di fold latih · tuning dengan CV data latih · data uji dipakai sekali (`03 --final`, di akhir) ·
data tulisan sendiri tidak dipakai melatih · foto tanpa identitas.

## Dokumen
`docs/01_Project_Charter.md` (L1) · `02_Dokumen_Desain.md` (L2) · `03_Kanban_dan_Logbook.md` (L3) · `04_Laporan_Progres_1.md` (L4) · `05_Bahan_CP2_Presentasi.md`
