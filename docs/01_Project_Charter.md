# L1 — Project Charter · Kelompok 4
**Klasifikasi Citra Digit Tulisan Tangan untuk Digitalisasi Formulir** · Artificial Intelligence · S1 Informatika UNP
Dosen: Dr. Yeka Hendriyani, S.Kom., M.Kom · Periode: 30 Nov – 14 Des 2026 · Repo: `ai-kelompok-04`

## 1. Tim
| Peran | Nama | NIM |
|---|---|---|
| Ketua / PM | [isi] | [isi] |
| Data Engineer | [isi] | [isi] |
| Model Engineer | [isi] | [isi] |
| App / Integration Engineer | [isi] | [isi] |
| QA & Ethics Officer | [isi] | [isi] |

## 2. Latar belakang & masalah
Staf TU mengetik ulang angka tulisan tangan (nilai, nomor kursi, kode ruang) dari formulir kertas: lambat dan rawan salah ketik.
Model klasifikasi citra dapat membantu, tetapi akurasi tinggi pada `load_digits` belum tentu berlaku pada tulisan nyata.
Dari kode awal: MLP salah 7/360 pada data uji, namun hanya 7/10 benar pada digit font komputer → ada **kesenjangan** data standar vs nyata.

**Pertanyaan mendasar:** Bagaimana membangun pembaca digit tulisan tangan yang akurat pada tulisan nyata, tahu kapan harus ragu, dan tidak menyebabkan kesalahan rekap yang merugikan?

## 3. Rumusan masalah (terukur)
1. Berapa macro F1 MLP dibanding Baseline, Logistic Regression, dan Random Forest pada data uji `load_digits`?
2. Berapa akurasi model pada ≥ 100 digit tulisan tangan kelompok sendiri, dan mengapa berbeda dari `load_digits`?
3. Berapa ambang keyakinan yang menyeimbangkan jumlah prediksi otomatis (coverage) dan kesalahan?

## 4. Tujuan & metrik keberhasilan
| Indikator | Minimal | Baik | Sangat baik |
|---|---|---|---|
| Macro F1 load_digits (uji) | ≥ 0,95 | ≥ 0,97 | ≥ 0,98 |
| Akurasi tulisan sendiri | ≥ 0,70 | ≥ 0,80 | ≥ 0,90 |
| Akurasi bagian otomatis (ambang) | ≥ 0,90 | ≥ 0,95 | ≥ 0,98 |
| Skenario uji aplikasi lulus | 4/6 | 5/6 | 6/6 |

Metrik utama: macro F1 (load_digits), akurasi (tulisan sendiri), coverage + akurasi bagian otomatis (reject option).
Data uji dipakai **satu kali** di akhir.

## 5. Ruang lingkup
**Termasuk:** 4 model (Baseline, LogReg, MLP, RF) + CV; min. 2 perbaikan (tuning MLP, augmentasi; + praproses & ambang); Flask `/predict` + log SQLite; model card & kajian risiko.
**Tidak termasuk:** pengenalan multi-digit/segmentasi baris formulir, deep learning (CNN), deployment produksi.

## 6. Pengguna & alur rekap
Foto/crop digit dari formulir → praproses 8×8 → model → (keyakinan ≥ ambang → **otomatis**) / (< ambang → **perlu dicek manual** oleh staf) → log SQLite → rekap. Hasil otomatis tetap diverifikasi secara sampel.

## 7. Deliverable & jadwal
| Kode | Luaran | Tenggat |
|---|---|---|
| L1 | Project Charter (dokumen ini) | 1 Des 23.59 |
| L2 | Dokumen desain + repository | 3 Des 23.59 |
| L3 | Kanban + logbook | 3 Des 23.59 |
| L4 | Progres 1 | 6 Des 23.59 |
| L5 | Progres 2 | 10 Des 23.59 |
| L6 | Laporan, slide, video, tag v1.0 | 12 Des 23.59 |
| L7 | Refleksi + peer assessment | 14 Des 23.59 |
Checkpoint: CP1 (2 Des, daring) · CP2 (7 Des, presentasi 5 menit) · CP3 (10 Des, demo internal) · Presentasi akhir 14 Des.

## 8. Risiko utama
| Risiko | Dampak | Mitigasi |
|---|---|---|
| Domain shift (foto vs 8×8 load_digits) | Akurasi tulisan sendiri turun | Praproses v2, augmentasi, ambang keyakinan |
| Salah baca nilai mahasiswa | Merugikan mahasiswa | Reject option + verifikasi manusia + sampel audit |
| Data < 100 / < 10 penulis | Evaluasi tidak valid | Jadwal pengumpulan 4–5 Des, cek harian |
| Foto memuat identitas | Pelanggaran privasi | Crop area digit, kode P01–P10, foto asli tidak disimpan |
| Kebocoran data (leakage) | Hasil terlalu optimis | Scaling dalam Pipeline, augmentasi hanya di fold latih, uji dipakai sekali |

## 9. Persetujuan
Ketua: ______  Dosen (CP1, 2 Des): ______
