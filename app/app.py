"""app.py - Flask: POST /predict menerima unggahan gambar digit -> digit, probabilitas, status.
Status: "otomatis" (keyakinan >= ambang) atau "perlu dicek manual". Log SQLite tiap prediksi.

Jalankan:  python app/app.py     lalu buka http://127.0.0.1:5000
"""
import os, sys, json, sqlite3, io
from datetime import datetime
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template, g
from PIL import Image, UnidentifiedImageError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from praproses_k4 import array_ke_fitur_v2, GambarKosongError

FORMAT_OK = {"png", "jpg", "jpeg"}
MAKS_BYTE = 5 * 1024 * 1024


def muat_model():
    path = os.path.join(ROOT, "models", "model_final.joblib")
    if not os.path.exists(path):
        raise SystemExit("models/model_final.joblib belum ada. Jalankan: python src/04_ambang_keyakinan.py")
    cfg = json.load(open(os.path.join(ROOT, "models", "konfigurasi.json")))
    return joblib.load(path), cfg


def buat_app(db_path=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAKS_BYTE
    app.config["DB_PATH"] = db_path or os.environ.get("DB_PATH", os.path.join(ROOT, "app", "log.db"))
    model, cfg = muat_model()
    ambang = float(os.environ.get("AMBANG", cfg["ambang"]))

    def db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DB_PATH"])
            g.db.execute("""CREATE TABLE IF NOT EXISTS log(
                id INTEGER PRIMARY KEY AUTOINCREMENT, waktu TEXT, prediksi INTEGER,
                keyakinan REAL, status TEXT)""")
        return g.db

    @app.teardown_appcontext
    def tutup(_):
        d = g.pop("db", None)
        if d: d.close()

    @app.get("/")
    def index():
        return render_template("index.html", ambang=ambang)

    @app.get("/health")
    def health():
        return jsonify(status="ok", ambang=ambang)

    @app.post("/predict")
    def predict():
        f = request.files.get("file")
        if f is None or f.filename == "":
            return jsonify(error="Tidak ada berkas. Kirim gambar pada field 'file'."), 400
        ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
        if ext not in FORMAT_OK:
            return jsonify(error=f"Format '.{ext}' tidak didukung. Gunakan PNG/JPG/JPEG."), 400
        try:
            img = Image.open(io.BytesIO(f.read())); img.load()
        except (UnidentifiedImageError, OSError):
            return jsonify(error="Berkas bukan gambar yang valid."), 400
        try:
            fitur = array_ke_fitur_v2(img.convert("RGB"))
        except GambarKosongError as e:
            return jsonify(error=str(e) + " Pastikan ada digit pada gambar."), 422

        proba = model.predict_proba(fitur)[0]
        digit, keyakinan = int(proba.argmax()), float(proba.max())
        status = "otomatis" if keyakinan >= ambang else "perlu dicek manual"
        c = db()
        c.execute("INSERT INTO log(waktu,prediksi,keyakinan,status) VALUES(?,?,?,?)",
                  (datetime.now().isoformat(timespec="seconds"), digit, keyakinan, status))
        c.commit()
        return jsonify(digit=digit, keyakinan=round(keyakinan, 4), status=status, ambang=ambang,
                       probabilitas={str(i): round(float(p), 4) for i, p in enumerate(proba)})

    @app.get("/log")
    def log():
        rows = db().execute("SELECT id,waktu,prediksi,keyakinan,status FROM log ORDER BY id DESC LIMIT 100").fetchall()
        return jsonify([dict(id=r[0], waktu=r[1], prediksi=r[2], keyakinan=round(r[3], 4), status=r[4]) for r in rows])

    @app.errorhandler(413)
    def terlalu_besar(_):
        return jsonify(error="Berkas terlalu besar (maks 5 MB)."), 413

    return app


if __name__ == "__main__":
    buat_app().run(host="127.0.0.1", port=5000, debug=False)
