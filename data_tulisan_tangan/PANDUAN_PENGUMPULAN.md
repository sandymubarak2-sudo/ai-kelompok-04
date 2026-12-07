# Panduan Pengumpulan Digit Tulisan Tangan (Data Engineer)

Target: **≥ 100 citra, ≥ 10 penulis, ≥ 10 citra per digit (0–9).**

## Cara menulis & memotret
1. Siapkan kertas putih polos. Tiap penulis menulis digit 0–9 (boleh 2 set → 20 citra/penulis) dengan
   pulpen/spidol hitam, ukuran kira-kira 3–4 cm, beri jarak antar digit.
2. Gunakan cahaya merata, foto tegak lurus (tanpa bayangan tangan).
3. Beri kode penulis anonim **P01–P10** (catat kode ↔ orang hanya di catatan pribadi, jangan di repo).
4. **Crop** hanya area satu digit per gambar. Jangan ada nama / tanda tangan / identitas.
   Jangan simpan foto asli di repo (`foto_asli/` sudah di-.gitignore).
5. Variasikan: ada penulis kidal, gaya tulis berbeda (untuk analisis keadilan antar-penulis).

## Penamaan & folder
`data_tulisan_tangan/foto/<digit>/<digit>_<kodepenulis>_<nomor>.png` → contoh `foto/7/7_P03_2.png`

## Metadata
Jalankan `python src/siapkan_metadata.py` → membuat `metadata.csv`
(`nama_file, digit_sebenarnya, kode_penulis`).

## Periksa
`python src/02_uji_tulisan_sendiri.py` → lihat `results/periksa_visual_8x8_asli.png`:
digit harus terbaca jelas sebagai 8×8. Jika banyak yang rusak, foto ulang / ubah parameter praproses.

> Folder `demo/` berisi data **font komputer** hanya untuk uji bahwa kode berjalan. **Bukan** data penelitian.
