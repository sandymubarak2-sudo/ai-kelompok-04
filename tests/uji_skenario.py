"""uji_skenario.py - 6 skenario uji aplikasi (panduan §8). Menjalankan Flask test client,
DB sementara, menulis results/uji_skenario_aplikasi.md. Tidak ada hasil yang disetel-ulang agar lulus.

Jalankan: python tests/uji_skenario.py
"""
import os, sys, io, tempfile, sqlite3
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from app import buat_app

FONT = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans-Bold.ttf")


def digit_img(d, latar=255, tinta=20, ukuran=140, rot=0):
    img = Image.new("L", (220, 220), latar)
    ImageDraw.Draw(img).text((110, 110), str(d), font=ImageFont.truetype(FONT, ukuran), fill=tinta, anchor="mm")
    return img.rotate(rot, fillcolor=latar) if rot else img


def png(img):
    b = io.BytesIO(); img.convert("RGB").save(b, "PNG"); b.seek(0); return b


def kirim(c, data, nama):
    return c.post("/predict", data={"file": (data, nama)}, content_type="multipart/form-data")


tmp = os.path.join(tempfile.mkdtemp(), "uji.db")
app = buat_app(db_path=tmp); c = app.test_client()
hasil = []

# 1 digit jelas
r = kirim(c, png(digit_img(7)), "tujuh.png"); j = r.get_json()
hasil.append((1, "Digit jelas", "digit 7 tebal, kertas putih", "prediksi 7, status otomatis",
              f"HTTP {r.status_code}, digit={j.get('digit')}, keyakinan={j.get('keyakinan')}, status={j.get('status')}",
              r.status_code == 200 and j["digit"] == 7 and j["status"] == "otomatis"))

# 2 digit ambigu: 4 dan 9 ditumpuk
a4 = np.array(digit_img(4)); a9 = np.array(digit_img(9))
amb = Image.fromarray(np.minimum(a4, a9))
r = kirim(c, png(amb), "ambigu.png"); j = r.get_json()
hasil.append((2, "Digit ambigu", "tumpukan 4 dan 9", "status 'perlu dicek manual' bila keyakinan < ambang",
              f"HTTP {r.status_code}, digit={j.get('digit')}, keyakinan={j.get('keyakinan')}, status={j.get('status')}",
              r.status_code == 200 and (j["status"] == "perlu dicek manual" if j["keyakinan"] < j["ambang"] else True)
              and j["status"] == "perlu dicek manual"))

# 3 gambar kosong
r = kirim(c, png(Image.new("L", (220, 220), 250)), "kosong.png"); j = r.get_json()
hasil.append((3, "Gambar kosong", "kertas putih tanpa tulisan", "pesan error jelas, tidak crash",
              f"HTTP {r.status_code}, error='{j.get('error')}'", r.status_code in (400, 422) and "error" in j))

# 4 format salah
r1 = kirim(c, io.BytesIO(b"%PDF-1.4 dummy"), "dokumen.pdf"); r2 = kirim(c, io.BytesIO(b"halo"), "catatan.txt")
hasil.append((4, "Format salah", "file .pdf dan .txt", "HTTP 400, pesan format tidak didukung",
              f"pdf: HTTP {r1.status_code}; txt: HTTP {r2.status_code}; pesan='{r1.get_json().get('error')}'",
              r1.status_code == 400 and r2.status_code == 400))

# 5 latar gelap
r = kirim(c, png(digit_img(7, latar=0, tinta=240)), "gelap.png"); j = r.get_json()
hasil.append((5, "Latar gelap", "digit 7 putih di latar hitam", "praproses menangani (prediksi 7) atau sistem menyatakan ragu",
              f"HTTP {r.status_code}, digit={j.get('digit')}, keyakinan={j.get('keyakinan')}, status={j.get('status')}",
              r.status_code == 200 and (j["digit"] == 7 or j["status"] == "perlu dicek manual")))

# 6 log: lima unggahan baru -> tepat 5 baris (pada DB baru)
tmp2 = os.path.join(tempfile.mkdtemp(), "log6.db"); c2 = buat_app(db_path=tmp2).test_client()
for d in (1, 3, 5, 7, 9):
    kirim(c2, png(digit_img(d)), f"{d}.png")
baris = sqlite3.connect(tmp2).execute("SELECT waktu,prediksi,keyakinan,status FROM log").fetchall()
hasil.append((6, "Log tersimpan", "5 unggahan", "5 baris log (waktu, prediksi, keyakinan, status)",
              f"{len(baris)} baris; contoh: {baris[0] if baris else '-'}", len(baris) == 5 and all(all(v is not None for v in b) for b in baris)))

lulus = sum(h[5] for h in hasil)
md = ["# Hasil Uji 6 Skenario Aplikasi\n", f"**Lulus {lulus} dari 6** (target: minimal 4 · baik 5 · sangat baik 6)\n",
      "| No | Skenario | Masukan | Harapan | Hasil aktual | Lulus |", "|---|---|---|---|---|---|"]
for n, s, m, h, a_, ok in hasil:
    md.append(f"| {n} | {s} | {m} | {h} | {a_} | {'✅' if ok else '❌'} |")
md.append("\n> Masukan skenario dibuat dari gambar font komputer (sintetis), bukan foto kertas sungguhan. "
          "QA wajib mengulang dengan foto nyata sebelum 11 Des.")
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
open(os.path.join(ROOT, "results", "uji_skenario_aplikasi.md"), "w", encoding="utf-8").write("\n".join(md))
print("\n".join(md))
