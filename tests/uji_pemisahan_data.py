"""uji_pemisahan_data.py - bukti bahwa model & ambang dipilih TANPA memakai digit tulisan sendiri.

Aturan metodologi: digit tulisan sendiri (data_tulisan_tangan/) khusus uji. Skrip pemilih model/ambang
(01, 03, 04, augmentasi, utils) tidak boleh membaca, mengimpor, atau menyebut data itu.
Juga memastikan konfigurasi yang dipakai aplikasi mencatat dasar pemilihannya.
Jalankan: python tests/uji_pemisahan_data.py      (kode keluar 1 bila ada pelanggaran)
"""
import os, re, sys, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PEMILIH = ["01_cv_empat_model.py", "03_tuning_augmentasi.py", "04_ambang_keyakinan.py", "augmentasi.py", "utils.py"]
TERLARANG = ["data_tulisan_tangan", "metadata.csv", "uji_tulisan_sendiri", "praproses_k4", "gambar_ke_fitur", "foto_asli"]
hasil = []

for nama in PEMILIH:
    path = os.path.join(ROOT, "src", nama)
    isi = open(path, encoding="utf-8").read()
    # abaikan komentar/docstring yang hanya menegaskan larangan: periksa baris kode saja
    kode = "\n".join(l for l in isi.splitlines() if not l.strip().startswith("#"))
    kode = re.sub(r'"""(.*?)"""', "", kode, flags=re.S)
    temu = [t for t in TERLARANG if t in kode]
    hasil.append((f"src/{nama} tidak menyentuh data tulisan sendiri", not temu, f"ditemukan: {temu}" if temu else "bersih"))

cfg_path = os.path.join(ROOT, "models", "konfigurasi.json")
if os.path.exists(cfg_path):
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    ok = all(k in cfg for k in ("model", "parameter", "dasar_pemilihan", "ambang")) and "tulisan sendiri tidak dipakai" in cfg["dasar_pemilihan"]
    hasil.append(("konfigurasi.json mencatat model, parameter, dan dasar pemilihan", ok, cfg.get("dasar_pemilihan", "kosong")))
else:
    hasil.append(("konfigurasi.json mencatat dasar pemilihan", False, "models/konfigurasi.json belum ada: jalankan src/04_ambang_keyakinan.py"))

tuning = os.path.join(ROOT, "results", "ringkasan_tuning.json")
if os.path.exists(tuning) and os.path.exists(cfg_path):
    t = json.load(open(tuning, encoding="utf-8"))
    cocok = t["konfigurasi_terpilih"] == cfg["model"]
    hasil.append(("model_final sama dengan pilihan 03 (CV load_digits)", cocok, f"03: {t['konfigurasi_terpilih']} | konfigurasi: {cfg.get('model')}"))

lulus = sum(h[1] for h in hasil)
print(f"Lulus {lulus} dari {len(hasil)}\n")
for n, ok, r in hasil:
    print(("PASS " if ok else "FAIL ") + n + " | " + r)
sys.exit(0 if lulus == len(hasil) else 1)