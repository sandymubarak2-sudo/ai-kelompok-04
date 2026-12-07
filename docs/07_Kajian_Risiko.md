# Kajian Risiko Kesalahan Rekap · Kelompok 4

## 1. Dampak kesalahan
Satu digit salah pada nilai/nomor kursi/kode ruang dapat mengubah nilai mahasiswa atau menempatkan mahasiswa di ruang yang salah. Kerugian ditanggung mahasiswa, sementara kesalahan tidak terlihat jika tidak diaudit.

## 2. Perhitungan eksposur (ilustrasi, bukan klaim)
Dengan ambang 0,85 pada validasi: akurasi otomatis 99,63% (≈ 3,7 salah per 1.000 digit otomatis). Nilai dua digit (mis. "85") benar jika **kedua** digit benar → galat ≈ 2× lipat (≈ 0,7%). Pada tulisan nyata galat bisa jauh lebih besar (lihat temuan 1→2 dengan keyakinan 1,0), sehingga angka ini adalah **batas bawah**.

## 3. Matriks risiko
| # | Risiko | Kemungkinan | Dampak | Mitigasi | PIC |
|---|---|---|---|---|---|
| R1 | Salah baca dengan keyakinan tinggi (overconfident) | Sedang–tinggi | Tinggi | Audit sampel hasil otomatis (usulan: ≥10% acak + semua nilai batas lulus/tidak lulus); kalibrasi ambang dengan data nyata | QA & Ethics |
| R2 | Digit ambigu lolos otomatis | Sedang | Tinggi | Ambang konservatif; tampilkan probabilitas dua teratas (perbaikan lanjutan) | Model Eng. |
| R3 | Domain shift foto vs data latih | Tinggi | Sedang | Praproses v2, augmentasi, data uji tulisan nyata | Data/Model Eng. |
| R4 | Bias antar-penulis (kidal, gaya berbeda) | Sedang | Sedang | Laporan akurasi per penulis, tambah variasi penulis | QA & Ethics |
| R5 | Foto memuat nama/tanda tangan | Rendah–sedang | Tinggi (privasi) | Crop hanya digit, kode P01–P10, foto asli tidak disimpan/di-commit | Data Eng. |
| R6 | Staf terlalu percaya status "otomatis" (automation bias) | Sedang | Tinggi | Antarmuka menampilkan keyakinan; prosedur: nilai kritis selalu dicek | PM |
| R7 | Log berisi data pribadi | Rendah | Sedang | Log tanpa gambar dan tanpa identitas | App Eng. |

## 4. Prosedur operasional yang diusulkan
1. Semua "perlu dicek manual" diverifikasi staf terhadap formulir asli.
2. Hasil "otomatis" diaudit acak (≥10%) dan semua nilai di sekitar batas kelulusan dicek penuh.
3. Jika audit menemukan galat > 1%, hentikan mode otomatis dan naikkan ambang.
4. Mahasiswa dapat mengajukan koreksi; ada jejak log untuk penelusuran.

## 5. Jawaban pertanyaan checkpoint: "Siapa bertanggung jawab jika rekap nilai salah?"
Sistem hanyalah alat bantu. Tanggung jawab keputusan akhir ada pada **staf TU/unit yang mengesahkan rekap**, bukan pada model. Tim pengembang bertanggung jawab atas **kejujuran kinerja dan batasan** yang didokumentasikan (model card), serta atas desain yang mewajibkan verifikasi manusia. Untuk konteks tugas ini, hal tersebut perlu disepakati dengan dosen/unit terkait sebelum dipakai nyata.
