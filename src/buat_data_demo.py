"""buat_data_demo.py - membuat data DEMO (digit dari font komputer + distorsi acak)
HANYA untuk menguji bahwa pipeline berjalan sebelum data tulisan tangan asli terkumpul.

!!! DATA DEMO BUKAN TULISAN TANGAN. Jangan dilaporkan sebagai hasil penelitian. !!!

Keluaran: data_tulisan_tangan/demo/foto/<digit>/*.png + metadata.csv (penulis = F01..F10)
"""
import os, csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
from utils import ROOT

rng = np.random.default_rng(7)
fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
fonts = [f for f in sorted(os.listdir(fdir)) if f.startswith("DejaVu") and "Math" not in f
         and "Display" not in f][:10]
out = os.path.join(ROOT, "data_tulisan_tangan", "demo")
rows = []
for d in range(10):
    os.makedirs(os.path.join(out, "foto", str(d)), exist_ok=True)
    for k, fn in enumerate(fonts):
        for rep in range(1):
            img = Image.new("L", (200, 200), 255)
            ft = ImageFont.truetype(os.path.join(fdir, fn), int(rng.integers(100, 150)))
            dr = ImageDraw.Draw(img)
            dr.text((100, 100), str(d), font=ft, fill=int(rng.integers(0, 60)), anchor="mm")
            img = img.rotate(float(rng.uniform(-12, 12)), fillcolor=255, resample=Image.BICUBIC)
            nama = f"{d}_F{k+1:02d}_{rep}.png"
            img.save(os.path.join(out, "foto", str(d), nama))
            rows.append([nama, d, f"F{k+1:02d}"])
with open(os.path.join(out, "metadata.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["nama_file", "digit_sebenarnya", "kode_penulis"]); w.writerows(rows)
print(f"{len(rows)} gambar DEMO dibuat di {out}")
