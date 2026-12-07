# CP2 — Presentasi Progres 5 Menit (Senin, 7 Des 2026)
Satu orang per slide (tiap anggota wajib bicara). ±1 menit/slide.

| # | Slide | Isi ringkas | Pembicara |
|---|---|---|---|
| 1 | Masalah & alur | Rekap formulir TU lambat & rawan salah; alur foto → 8×8 → model → otomatis/ragu → log | Ketua/PM |
| 2 | Data | load_digits 1.797 (1.437 latih/360 uji); tulisan sendiri: n citra, n penulis, contoh `periksa_visual_8x8_asli.png` | Data Engineer |
| 3 | Hasil 4 model | Tabel CV (A.1); MLP uji 0,980 macro F1; 7/360 salah; confusion matrix | Model Engineer |
| 4 | Tuning & augmentasi | Tabel sebelum–sesudah (A.3); temuan: augmentasi tidak naik di CV, diuji di tulisan sendiri | Model Engineer / App Engineer (rencana Flask) |
| 5 | Risiko & rencana | Domain shift, risiko salah nilai, reject option; rencana 8–14 Des | QA & Ethics |

Pertanyaan yang mungkin ditanya: (1) mengapa tulisan sendiri lebih rendah? (2) langkah praproses paling berpengaruh? (3) bagaimana ambang dipilih? (4) pasangan digit tertukar? (5) siapa bertanggung jawab jika rekap salah?
