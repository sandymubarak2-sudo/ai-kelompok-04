# Hasil Uji 6 Skenario Aplikasi

**Lulus 4 dari 6** (target: minimal 4 · baik 5 · sangat baik 6)

| No | Skenario | Masukan | Harapan | Hasil aktual | Lulus |
|---|---|---|---|---|---|
| 1 | Digit jelas | digit 7 tebal, kertas putih | prediksi 7, status otomatis | HTTP 200, digit=7, keyakinan=0.6005, status=perlu dicek manual | ❌ |
| 2 | Digit ambigu | tumpukan 4 dan 9 | status 'perlu dicek manual' bila keyakinan < ambang | HTTP 200, digit=4, keyakinan=0.8676, status=otomatis | ❌ |
| 3 | Gambar kosong | kertas putih tanpa tulisan | pesan error jelas, tidak crash | HTTP 422, error='Gambar kosong atau kontras terlalu rendah. Pastikan ada digit yang jelas (tinta gelap di kertas terang) lalu coba lagi.' | ✅ |
| 4 | Format salah | file .pdf dan .txt | HTTP 400, pesan format tidak didukung | pdf: HTTP 400; txt: HTTP 400; pesan='Format '.pdf' tidak didukung. Gunakan PNG, JPG, atau JPEG.' | ✅ |
| 5 | Latar gelap | digit 7 putih di latar hitam | praproses menangani (prediksi 7) atau sistem menyatakan ragu | HTTP 200, digit=7, keyakinan=0.5913, status=perlu dicek manual | ✅ |
| 6 | Log tersimpan | 5 unggahan | 5 baris log (waktu, prediksi, keyakinan, status) | 5 baris; contoh: ('2026-12-10T14:39:41', 2, 0.9995792974574662, 'otomatis') | ✅ |

> Masukan skenario dibuat dari gambar font komputer (sintetis), bukan foto kertas sungguhan. QA wajib mengulang dengan foto nyata sebelum 11 Des.