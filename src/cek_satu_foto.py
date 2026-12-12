"""cek_satu_foto.py - memeriksa prediksi, keyakinan, dan status SATU atau BEBERAPA foto digit.

Memakai model final (models/model_final.joblib), praproses v3, dan ambang dari models/konfigurasi.json
(sama persis dengan aplikasi Flask). Tidak menulis log dan tidak menyimpan apa pun.

Contoh:
    python src/cek_satu_foto.py data_tulisan_tangan/foto/7/7_P03_0.png
    python src/cek_satu_foto.py foto1.png foto2.jpg
    python src/cek_satu_foto.py foto1.png --lihat        # juga menyimpan gambar 8x8 yang dilihat model
"""
import os, sys, json, argparse
import numpy as np
import joblib
from PIL import Image
from utils import ROOT, MODEL_DIR
from praproses_k4 import array_ke_fitur_v3, GambarKosongError

ap = argparse.ArgumentParser()
ap.add_argument("foto", nargs="+", help="path satu atau beberapa foto digit (PNG/JPG)")
ap.add_argument("--lihat", action="store_true", help="simpan gambar 8x8 hasil praproses ke results/cek_<nama>.png")
a = ap.parse_args()

model_path = os.path.join(MODEL_DIR, "model_final.joblib")
if not os.path.exists(model_path):
    sys.exit("[!] models/model_final.joblib belum ada. Jalankan dulu: python src/04_ambang_keyakinan.py")
model = joblib.load(model_path)
cfg_path = os.path.join(MODEL_DIR, "konfigurasi.json")
ambang = json.load(open(cfg_path, encoding="utf-8")).get("ambang", 0.85) if os.path.exists(cfg_path) else 0.85

for path in a.foto:
    print(f"\n=== {path}")
    if not os.path.exists(path):
        print("  [!] File tidak ditemukan."); continue
    try:
        fitur = array_ke_fitur_v3(Image.open(path))
    except GambarKosongError as e:
        print(f"  [!] Tidak bisa dibaca: {e}"); continue
    except Exception as e:
        print(f"  [!] Bukan gambar yang valid: {e}"); continue
    proba = model.predict_proba(fitur)[0]
    urut = np.argsort(proba)[::-1]
    keyakinan = float(proba[urut[0]])
    status = "otomatis" if keyakinan >= ambang else "perlu dicek manual"
    print(f"  Prediksi : {int(model.classes_[urut[0]])}")
    print(f"  Keyakinan: {keyakinan * 100:.1f}%  (ambang {ambang * 100:.0f}%)")
    print(f"  Status   : {status}")
    print("  3 teratas: " + ", ".join(f"{int(model.classes_[i])} ({proba[i] * 100:.1f}%)" for i in urut[:3]))
    if a.lihat:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        out = os.path.join(ROOT, "results", "cek_" + os.path.splitext(os.path.basename(path))[0] + ".png")
        plt.figure(figsize=(2.2, 2.2)); plt.imshow(fitur.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
        plt.axis("off"); plt.title(f"{int(model.classes_[urut[0]])} ({keyakinan * 100:.0f}%)"); plt.savefig(out, dpi=120, bbox_inches="tight")
        print(f"  Gambar 8x8 disimpan: {os.path.relpath(out, ROOT)}")
