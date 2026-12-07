# Kelompok 4 — Klasifikasi Citra Digit Tulisan Tangan untuk Digitalisasi Formulir
Artificial Intelligence · S1 Informatika · Universitas Negeri Padang · Dr. Yeka Hendriyani, S.Kom., M.Kom

**Status: Progres hingga CP2 (7 Desember 2026).** Sudah ada: Charter, desain, Kanban/logbook, CV 4 model, confusion matrix,
alat uji tulisan sendiri, tuning MLP, augmentasi, praproses v2. **Belum:** ambang keyakinan (8 Des), Flask + SQLite (9 Des),
model card & kajian risiko (10 Des), 6 skenario uji, laporan akhir.

## Logbook & Manajemen Proyek
- **Repositori GitHub:** https://github.com/sandymubarak2-sudo/ai-kelompok-04
- **Papan Trello (Logbook & Kanban):** [AI Kelompok 4 - Klasifikasi Digit](https://trello.com/b/D5HgdEmH/ai-kelompok-4-klasifikasi-digit)
- **Tim Kelompok 4:**
  - **Sandy Mubarak (25343156)** — Project Manager / Dokumentasi
  - **Vinto** — Data Engineer
  - **Rifky** — Model Engineer
  - **Wahyu** — App & Integration Engineer

## Menjalankan
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/01_cv_empat_model.py        # ±10 detik: tabel CV, confusion matrix, contoh salah
python src/03_tuning_augmentasi.py     # ±3–4 menit: GridSearchCV + augmentasi + tabel sebelum-sesudah
python jalankan_semua.py               # semua sekaligus