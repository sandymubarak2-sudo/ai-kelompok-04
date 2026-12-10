"""uji_ketahanan.py - uji tambahan ketahanan aplikasi Flask (masukan buruk, migrasi log lama, peringatan).
Melengkapi tests/uji_skenario.py (6 skenario). Memakai DB sementara; tidak menyentuh app/log.db.
Jalankan: python tests/uji_ketahanan.py      (kode keluar 1 bila ada yang gagal)
"""
import os, sys, io, tempfile, sqlite3
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from app import buat_app

FONT = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans-Bold.ttf")


def digit_img(d, ukuran=140, latar=255, tinta=20, lebar=220):
    img = Image.new("L", (lebar, 220), latar)
    ImageDraw.Draw(img).text((lebar // 2, 110), str(d), font=ImageFont.truetype(FONT, ukuran), fill=tinta, anchor="mm")
    return img


def bytes_gambar(img, fmt="PNG"):
    b = io.BytesIO(); img.save(b, fmt); b.seek(0); return b


def kirim(c, data, nama, **form):
    return c.post("/predict", data={"file": (data, nama), **form}, content_type="multipart/form-data")


tmp = os.path.join(tempfile.mkdtemp(), "uji.db")
c = buat_app(db_path=tmp).test_client()
hasil = []


def cek(nama, ok, rincian):
    hasil.append((nama, bool(ok), rincian))


# 1 berkas 0 byte
r = kirim(c, io.BytesIO(b""), "kosong.png"); j = r.get_json()
cek("Berkas 0 byte", r.status_code == 400 and j["kode"] == "berkas_kosong", f"HTTP {r.status_code} {j.get('kode')}")

# 2 PNG rusak (header benar, isi terpotong)
png = bytes_gambar(digit_img(3)).read()
r = kirim(c, io.BytesIO(png[: len(png) // 3]), "rusak.png"); j = r.get_json()
cek("PNG terpotong/rusak", r.status_code == 400 and j["kode"] == "bukan_gambar", f"HTTP {r.status_code} {j.get('kode')}")

# 3 isi GIF tetapi bernama .png
r = kirim(c, bytes_gambar(digit_img(3), "GIF"), "palsu.png"); j = r.get_json()
cek("Isi GIF berekstensi .png", r.status_code == 400 and j["kode"] == "bukan_gambar", f"HTTP {r.status_code} {j.get('kode')}")

# 4 tanpa field file & metode salah
r1 = c.post("/predict", data={}, content_type="multipart/form-data"); r2 = c.get("/predict")
cek("Tanpa berkas / GET /predict", r1.status_code == 400 and r2.status_code == 405 and "error" in r2.get_json(),
    f"POST kosong {r1.status_code}; GET {r2.status_code}")

# 5 terlalu besar (>5 MB)
r = kirim(c, io.BytesIO(b"0" * (6 * 1024 * 1024)), "besar.png"); j = r.get_json()
cek("Berkas > 5 MB", r.status_code == 413 and "error" in j, f"HTTP {r.status_code}")

# 6 PNG transparan: digit hitam di latar transparan harus diperlakukan seperti latar putih
rgba = Image.new("RGBA", (220, 220), (0, 0, 0, 0)); gray = digit_img(7)
rgba.paste((0, 0, 0, 255), mask=Image.eval(gray, lambda v: 255 - v))
putih = bytes_gambar(gray.convert("RGB"))
rt = kirim(c, bytes_gambar(rgba), "transparan.png").get_json(); rp = kirim(c, putih, "putih.png").get_json()
cek("PNG transparan = latar putih", rt.get("digit") == rp.get("digit") and abs(rt["keyakinan"] - rp["keyakinan"]) < 0.05,
    f"transparan: {rt.get('digit')} ({rt.get('keyakinan')}); putih: {rp.get('digit')} ({rp.get('keyakinan')})")

# 7 banyak digit -> peringatan, status tetap mengikuti aturan ambang
tiga = Image.new("L", (660, 220), 255)
for i, d in enumerate((1, 5, 8)):
    tiga.paste(digit_img(d, lebar=220), (i * 220, 0))
j = kirim(c, bytes_gambar(tiga), "banyak.png").get_json()
aturan = j["status"] == ("otomatis" if j["keyakinan"] >= j["ambang"] else "perlu dicek manual")
cek("Banyak digit -> peringatan", any("objek" in p for p in j.get("peringatan", [])) and aturan,
    f"peringatan={j.get('peringatan')}; status={j.get('status')} ({j.get('keyakinan')})")

# 8 garis buku -> peringatan
buku = digit_img(4, ukuran=90, lebar=440).convert("L"); d = ImageDraw.Draw(buku)
for y in (30, 80, 130, 180):
    d.line([(0, y), (440, y)], fill=170, width=3)
j = kirim(c, bytes_gambar(buku), "buku.png").get_json()
cek("Garis buku -> peringatan", any("garis" in p for p in j.get("peringatan", [])), f"peringatan={j.get('peringatan')}")

# 9 aturan ambang tepat: status otomatis <=> keyakinan >= ambang (digit jelas, beberapa font)
oke = True; ket = []
for dg in range(10):
    j = kirim(c, bytes_gambar(digit_img(dg).convert("RGB")), f"{dg}.png").get_json()
    oke &= j["status"] == ("otomatis" if j["keyakinan"] >= j["ambang"] else "perlu dicek manual") and j["ambang"] == 0.85
    ket.append(f"{dg}->{j['digit']}:{j['keyakinan']:.2f}")
cek("Aturan ambang 0.85 konsisten", oke, " ".join(ket))

# 10 migrasi log lama (tanpa kolom sumber/peringatan) + data lama tetap ada
lama = os.path.join(tempfile.mkdtemp(), "lama.db"); con = sqlite3.connect(lama)
con.execute("CREATE TABLE log(id INTEGER PRIMARY KEY AUTOINCREMENT, waktu TEXT, prediksi INTEGER, keyakinan REAL, status TEXT)")
con.execute("INSERT INTO log(waktu,prediksi,keyakinan,status) VALUES('2026-12-07T12:00:00',2,0.99,'otomatis')"); con.commit(); con.close()
c2 = buat_app(db_path=lama).test_client()
kirim(c2, bytes_gambar(digit_img(5).convert("RGB")), "5.png", sumber="kanvas")
daftar = c2.get("/log?limit=5").get_json(); st = c2.get("/statistik").get_json()
cek("Migrasi log.db lama", len(daftar) == 2 and daftar[0]["sumber"] == "kanvas" and daftar[1]["sumber"] == "" and st["total"] == 2,
    f"{len(daftar)} baris; statistik={st}")

# 11 limit tidak valid tidak membuat server error; sumber liar dinormalkan
r = c.get("/log?limit=abc"); j = kirim(c, bytes_gambar(digit_img(2).convert("RGB")), "2.png", sumber="<script>").get_json()
cek("Parameter liar aman", r.status_code == 200 and j["sumber"] == "unggah", f"/log?limit=abc -> {r.status_code}; sumber={j['sumber']}")

# 12 halaman utama & 404 JSON
rh = c.get("/"); r404 = c.get("/tidak-ada")
cek("Halaman utama & 404", rh.status_code == 200 and b"Pembaca Digit" in rh.data and r404.status_code == 404 and "error" in r404.get_json(),
    f"/ {rh.status_code}; /tidak-ada {r404.status_code}")

lulus = sum(h[1] for h in hasil)
print(f"Lulus {lulus} dari {len(hasil)}\n")
for n, ok, rinci in hasil:
    print(("PASS " if ok else "FAIL ") + n + " | " + rinci)
sys.exit(0 if lulus == len(hasil) else 1)