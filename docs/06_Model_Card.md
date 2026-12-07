# L5 — Model Card · Pembaca Digit Tulisan Tangan (Kelompok 4)

## Ringkasan model
| Item | Isi |
|---|---|
| Tugas | Klasifikasi 10 kelas (digit 0–9) dari citra 8×8, skala 0–16 |
| Algoritma | `Pipeline(StandardScaler → MLPClassifier)`; 1 hidden layer 64 neuron, α=1e-3, lr=1e-3 (GridSearchCV) |
| Data latih | `load_digits` scikit-learn, 1.437 citra (split 80/20 stratified, seed 42) |
| Versi | scikit-learn 1.9.1 · `models/model_final.joblib` · `models/konfigurasi.json` |
| Keluaran | digit, probabilitas 10 kelas, status "otomatis" jika keyakinan ≥ **0,85**, selain itu "perlu dicek manual" |

## Penggunaan yang dimaksud
Membantu staf TU merekap **satu digit per gambar** (hasil crop) dari formulir. Bukan pengganti verifikasi manusia.

## Di luar cakupan
Pengenalan angka multi-digit/segmentasi baris, huruf, formulir utuh, keputusan akademik otomatis tanpa pengecekan, tulisan yang memuat identitas.

## Kinerja
| Evaluasi | Hasil | Sumber |
|---|---|---|
| CV 5-fold macro F1 (latih) | 0,981 ± 0,012 | `results/tabel_sebelum_sesudah_tuning_augmentasi.csv` |
| Coverage / akurasi otomatis pada validasi, ambang 0,85 | 93,6% / 99,6% (5 salah lolos dari 1.437; 6,4% dicek manual) | `results/ambang_keyakinan_kurva.csv` |
| Data uji `load_digits` (satu kali) | **[isi setelah `python src/03_tuning_augmentasi.py --final`]** | – |
| Tulisan tangan sendiri (≥100, ≥10 penulis) | **[isi dari `02_uji_tulisan_sendiri.py`]** | – |
| 6 skenario aplikasi | 4 dari 6 lulus (sintetis) | `results/uji_skenario_aplikasi.md` |

## Keterbatasan yang sudah terbukti
- **Domain shift.** Pada uji sintetis (digit font tebal), model memprediksi "1" sebagai "2" dengan keyakinan ±1,0, dan "7" hanya dengan keyakinan 0,60. Keyakinan tinggi **bukan jaminan benar**.
- **Ambang dari validasi `load_digits` cenderung terlalu longgar** untuk tulisan nyata: tumpukan 4+9 lolos "otomatis" pada keyakinan 0,87.
- Resolusi 8×8 membuang detail; digit mirip (3/8, 4/9, 1/7, 6/0) rentan tertukar.
- Sensitif terhadap ketebalan goresan, posisi/margin, dan kualitas foto.

## Keadilan antar-penulis
Akurasi per penulis dilaporkan di `results/uji_tulisan_sendiri_asli.png`. Periksa apakah penulis kidal/gaya tulis berbeda lebih sering salah; jika ya, laporkan dan jangan hanya menyajikan rata-rata.

## Etika & mitigasi
Prediksi ragu wajib dicek manual · hasil otomatis diaudit sampel (lihat `07_Kajian_Risiko.md`) · foto tidak memuat identitas, hanya crop digit, foto asli tidak disimpan · log hanya berisi waktu, prediksi, keyakinan, status (tanpa gambar).

## Rekomendasi sebelum dipakai nyata
Kalibrasi ulang ambang dengan data tulisan nyata (target salah-lolos serendah mungkin), tambah data latih nyata, dan pantau persentase "perlu dicek manual" serta hasil audit secara berkala.
