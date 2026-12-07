"""siapkan_metadata.py - membuat data_tulisan_tangan/metadata.csv otomatis dari nama file.
Format nama file wajib:  <digit>_<kodepenulis>_<nomor>.png   contoh: 7_P03_2.png
Letakkan di data_tulisan_tangan/foto/<digit>/ . Hanya crop area digit, TANPA nama/tanda tangan."""
import os, csv, re
from utils import ROOT
base = os.path.join(ROOT, "data_tulisan_tangan")
pola = re.compile(r"^(\d)_(P\d{2})_(\d+)\.(png|jpg|jpeg)$", re.I)
rows, salah = [], []
for d in range(10):
    folder = os.path.join(base, "foto", str(d))
    for fn in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if fn.startswith("."): continue
        m = pola.match(fn)
        if not m or int(m.group(1)) != d: salah.append(f"{d}/{fn}"); continue
        rows.append([fn, d, m.group(2).upper()])
with open(os.path.join(base, "metadata.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["nama_file", "digit_sebenarnya", "kode_penulis"]); w.writerows(rows)
print(f"{len(rows)} file tercatat | penulis: {len({r[2] for r in rows})}")
if salah: print("[!] Nama file tidak sesuai format / salah folder:", *salah, sep="\n  ")
