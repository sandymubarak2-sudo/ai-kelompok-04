"""app.py - Aplikasi Flask pembaca digit tulisan tangan (Kelompok 4).

Alur satu permintaan  POST /predict :
    unggahan -> validasi (kosong? format? gambar valid? ukuran?) -> ratakan transparansi + putar EXIF
             -> praproses array_ke_fitur_v3 (8x8, skala 0-16) -> model_final.joblib (predict_proba)
             -> status: keyakinan >= ambang (default 0.85) = "otomatis", selain itu "perlu dicek manual"
             -> catat ke SQLite (waktu, prediksi, keyakinan, status, sumber, peringatan) -> JSON

Aturan status TIDAK diubah oleh peringatan gambar. Peringatan (banyak objek, garis buku, digit kecil)
hanya informasi tambahan, kecuali Anda menyalakan PERINGATAN_PAKSA_MANUAL=1.

Jalankan:   python app/app.py          lalu buka http://127.0.0.1:5000
Variabel lingkungan (opsional): AMBANG, DB_PATH, PORT, PERINGATAN_PAKSA_MANUAL
Model dibuat oleh:  python src/04_ambang_keyakinan.py   (menghasilkan models/model_final.joblib)
"""
import io
import json
import os
import sqlite3
import sys
from datetime import datetime

import joblib
import numpy as np
from flask import Flask, g, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from praproses_k4 import GambarKosongError, _otsu, array_ke_fitur_v3 as praproses  # noqa: E402

FORMAT_OK = {"png", "jpg", "jpeg"}          # ekstensi yang diterima
FORMAT_ISI_OK = {"PNG", "JPEG"}             # isi berkas sebenarnya (bukan sekadar nama)
MAKS_BYTE = 5 * 1024 * 1024
MAKS_PIKSEL = 40_000_000                    # tolak gambar raksasa sebelum didekode (cegah memori habis)
AMBANG_DEFAULT = 0.85
STATUS_OTOMATIS = "otomatis"
STATUS_MANUAL = "perlu dicek manual"
SUMBER_OK = {"unggah", "kanvas"}
KOLOM_LOG = {"sumber": "TEXT", "peringatan": "TEXT"}   # kolom tambahan (ditambahkan otomatis bila belum ada)

Image.MAX_IMAGE_PIXELS = MAKS_PIKSEL * 2


class GambarTidakValid(Exception):
    """Galat input yang aman ditampilkan ke pengguna. Membawa kode, pesan, dan status HTTP."""

    def __init__(self, kode, pesan, http=400):
        super().__init__(pesan)
        self.kode, self.pesan, self.http = kode, pesan, http


# --------------------------------------------------------------------------- model & konfigurasi
def muat_model():
    path = os.path.join(ROOT, "models", "model_final.joblib")
    if not os.path.exists(path):
        raise SystemExit("models/model_final.joblib belum ada. Jalankan dulu:  python src/04_ambang_keyakinan.py")
    cfg_path = os.path.join(ROOT, "models", "konfigurasi.json")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    return joblib.load(path), cfg


def baca_ambang(cfg):
    """Ambang dari AMBANG (env) > konfigurasi.json > 0.85. Nilai di luar (0, 1] diabaikan."""
    for sumber in (os.environ.get("AMBANG"), cfg.get("ambang")):
        try:
            nilai = float(sumber)
        except (TypeError, ValueError):
            continue
        if 0 < nilai <= 1:
            return nilai
    return AMBANG_DEFAULT


# --------------------------------------------------------------------------- gambar
def buka_gambar(data):
    """bytes -> PIL.Image RGB (putih sebagai latar transparan). Melempar GambarTidakValid bila bermasalah."""
    if not data:
        raise GambarTidakValid("berkas_kosong", "Berkas kosong (0 byte). Pilih gambar lain.")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in FORMAT_ISI_OK:
            raise GambarTidakValid("bukan_gambar", "Isi berkas bukan PNG/JPG. Ubah nama saja tidak cukup; "
                                   "simpan ulang gambarnya sebagai PNG atau JPG.")
        if img.width * img.height > MAKS_PIKSEL:
            raise GambarTidakValid("gambar_terlalu_besar", "Dimensi gambar terlalu besar. "
                                   "Perkecil atau crop gambar sampai sekitar digitnya saja.")
        img.load()
    except GambarTidakValid:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise GambarTidakValid("bukan_gambar", "Berkas bukan gambar yang valid atau rusak.")
    try:
        img = ImageOps.exif_transpose(img)          # foto HP sering menyimpan orientasi di EXIF
    except Exception:                               # EXIF rusak tidak boleh menggagalkan prediksi
        pass
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")                  # PNG transparan: latar harus putih, bukan hitam
        latar = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(latar, rgba)
    return img.convert("RGB")


def periksa_peringatan(img):
    """Pemeriksaan ringan (heuristik) untuk masukan yang tidak ideal. Mengembalikan daftar kalimat.
    Tidak pernah melempar galat dan TIDAK mengubah status prediksi."""
    try:
        gray = np.array(ImageOps.grayscale(img))
        if gray.size == 0 or int(gray.max()) - int(gray.min()) < 25:
            return []                                # gambar kosong sudah ditangani GambarKosongError
        sinyal = gray if np.median(gray) < 128 else 255 - gray
        fg = sinyal > _otsu(sinyal)
        if fg.mean() > 0.5:
            fg = ~fg
        tinggi, lebar = fg.shape
        sisi = max(tinggi, lebar)
        hasil = []

        # (a) lebih dari satu objek besar -> kemungkinan foto banyak digit / banyak baris
        rapat = ndi.binary_dilation(fg, structure=np.ones((3, 3), bool), iterations=max(1, sisi // 60))
        label, n = ndi.label(rapat, structure=np.ones((3, 3), bool))
        if n:
            luas = ndi.sum(fg, label, index=np.arange(1, n + 1))
            besar = int(((luas >= 0.08 * luas.max()) & (luas >= 20)).sum())
            if besar >= 3:
                hasil.append(f"Terdeteksi {besar} objek terpisah. Sistem hanya membaca SATU digit; "
                             "crop satu digit per gambar agar hasilnya bisa dipercaya.")

        # (b) beberapa garis horizontal hampir selebar gambar -> garis buku
        penuh = fg.sum(axis=1) >= 0.85 * lebar
        pita = int(np.sum(penuh[1:] & ~penuh[:-1])) + int(penuh[0])
        if pita >= 2:
            hasil.append("Tampak garis buku/garis horizontal panjang di gambar. "
                         "Garis dapat terbaca sebagai bagian digit; gunakan kertas polos atau crop lebih dekat.")

        # (c) digit sangat kecil dibanding bingkai
        ys, xs = np.nonzero(fg)
        if len(ys) and max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) < 0.15 * sisi:
            hasil.append("Digit sangat kecil dibanding ukuran gambar. Crop lebih dekat ke digitnya.")
        return hasil
    except Exception:
        return []


def hitung_prediksi(model, fitur, ambang):
    """Probabilitas -> digit, keyakinan, status. Satu-satunya tempat aturan ambang diterapkan."""
    proba = model.predict_proba(fitur)[0]
    kelas = [int(k) for k in model.classes_]
    urut = np.argsort(proba)[::-1]
    digit, keyakinan = kelas[urut[0]], float(proba[urut[0]])
    return {
        "digit": digit,
        "keyakinan": keyakinan,
        "status": STATUS_OTOMATIS if keyakinan >= ambang else STATUS_MANUAL,
        "kandidat_kedua": {"digit": kelas[urut[1]], "keyakinan": float(proba[urut[1]])},
        "probabilitas": {str(k): float(p) for k, p in zip(kelas, proba)},
    }


# --------------------------------------------------------------------------- basis data
def siapkan_db(path):
    """Buat tabel log bila belum ada; tambahkan kolom baru pada log.db lama tanpa menghapus isinya."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        con.execute("""CREATE TABLE IF NOT EXISTS log(
            id INTEGER PRIMARY KEY AUTOINCREMENT, waktu TEXT, prediksi INTEGER,
            keyakinan REAL, status TEXT)""")
        ada = {r[1] for r in con.execute("PRAGMA table_info(log)")}
        for nama, tipe in KOLOM_LOG.items():
            if nama not in ada:
                con.execute(f"ALTER TABLE log ADD COLUMN {nama} {tipe}")
        con.commit()
    finally:
        con.close()


# --------------------------------------------------------------------------- aplikasi
def buat_app(db_path=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAKS_BYTE
    app.config["DB_PATH"] = db_path or os.environ.get("DB_PATH", os.path.join(ROOT, "app", "log.db"))
    model, cfg = muat_model()
    ambang = baca_ambang(cfg)
    paksa_manual = os.environ.get("PERINGATAN_PAKSA_MANUAL", "0") == "1"
    siapkan_db(app.config["DB_PATH"])

    def db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DB_PATH"])
        return g.db

    @app.teardown_appcontext
    def tutup(_):
        d = g.pop("db", None)
        if d is not None:
            d.close()

    def galat(kode, pesan, http):
        return jsonify(error=pesan, kode=kode), http

    @app.get("/")
    def index():
        return render_template("index.html", ambang=ambang, maks_mb=MAKS_BYTE // (1024 * 1024))

    @app.get("/health")
    def health():
        return jsonify(status="ok", ambang=ambang)

    @app.post("/predict")
    def predict():
        f = request.files.get("file")
        if f is None or f.filename == "":
            return galat("tidak_ada_berkas", "Belum ada gambar yang dikirim. Pilih berkas atau gambar di kanvas dulu.", 400)
        ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
        if ext not in FORMAT_OK:
            return galat("format_tidak_didukung", f"Format '.{ext}' tidak didukung. Gunakan PNG, JPG, atau JPEG.", 400)
        sumber = request.form.get("sumber", "unggah")
        sumber = sumber if sumber in SUMBER_OK else "unggah"

        try:
            img = buka_gambar(f.read())
            fitur = praproses(img)
        except GambarTidakValid as e:
            return galat(e.kode, e.pesan, e.http)
        except GambarKosongError:
            return galat("gambar_kosong", "Gambar kosong atau kontras terlalu rendah. Pastikan ada digit yang jelas "
                         "(tinta gelap di kertas terang) lalu coba lagi.", 422)
        try:
            hasil = hitung_prediksi(model, fitur, ambang)
        except Exception:
            app.logger.exception("Prediksi gagal")
            return galat("kesalahan_internal", "Terjadi kesalahan di server saat memprediksi. Coba gambar lain.", 500)

        peringatan = periksa_peringatan(img)
        if paksa_manual and peringatan:
            hasil["status"] = STATUS_MANUAL

        waktu = datetime.now().isoformat(timespec="seconds")
        log_tersimpan = True
        try:
            c = db()
            c.execute("INSERT INTO log(waktu,prediksi,keyakinan,status,sumber,peringatan) VALUES(?,?,?,?,?,?)",
                      (waktu, hasil["digit"], hasil["keyakinan"], hasil["status"], sumber, " | ".join(peringatan)))
            c.commit()
        except sqlite3.Error:
            app.logger.exception("Gagal menulis log")
            log_tersimpan = False

        return jsonify(
            digit=hasil["digit"],
            keyakinan=round(hasil["keyakinan"], 4),
            status=hasil["status"],
            perlu_manual=hasil["status"] == STATUS_MANUAL,
            ambang=ambang,
            waktu=waktu,
            sumber=sumber,
            kandidat_kedua={"digit": hasil["kandidat_kedua"]["digit"],
                            "keyakinan": round(hasil["kandidat_kedua"]["keyakinan"], 4)},
            probabilitas={k: round(v, 4) for k, v in hasil["probabilitas"].items()},
            fitur_8x8=np.round(fitur.reshape(8, 8), 1).tolist(),
            peringatan=peringatan,
            log_tersimpan=log_tersimpan,
        )

    @app.get("/log")
    def log():
        try:
            batas = max(1, min(int(request.args.get("limit", 100)), 500))
        except ValueError:
            batas = 100
        baris = db().execute("SELECT id,waktu,prediksi,keyakinan,status,sumber,peringatan FROM log "
                             "ORDER BY id DESC LIMIT ?", (batas,)).fetchall()
        return jsonify([dict(id=r[0], waktu=r[1], prediksi=r[2], keyakinan=round(r[3], 4), status=r[4],
                             sumber=r[5] or "", peringatan=r[6] or "") for r in baris])

    @app.get("/statistik")
    def statistik():
        total, oto, rata = db().execute(
            "SELECT COUNT(*), COALESCE(SUM(status=?),0), AVG(keyakinan) FROM log", (STATUS_OTOMATIS,)).fetchone()
        return jsonify(total=total, otomatis=int(oto), perlu_manual=total - int(oto),
                       rata_keyakinan=round(rata, 4) if rata is not None else None, ambang=ambang)

    @app.errorhandler(413)
    def terlalu_besar(_):
        return galat("berkas_terlalu_besar", f"Berkas terlalu besar (maksimal {MAKS_BYTE // (1024 * 1024)} MB). "
                     "Perkecil atau crop gambarnya.", 413)

    @app.errorhandler(404)
    def tidak_ada(_):
        return galat("tidak_ditemukan", "Halaman atau endpoint tidak ditemukan.", 404)

    @app.errorhandler(405)
    def metode_salah(_):
        return galat("metode_tidak_diizinkan", "Metode HTTP tidak diizinkan untuk alamat ini.", 405)

    @app.errorhandler(500)
    def internal(_):
        return galat("kesalahan_internal", "Terjadi kesalahan di server.", 500)

    return app


if __name__ == "__main__":
    buat_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)