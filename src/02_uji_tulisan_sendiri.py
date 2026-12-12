"""02_uji_tulisan_sendiri.py - uji model (dilatih di load_digits) pada digit tulisan tangan
yang dikumpulkan kelompok. Hasil dilaporkan TERPISAH dari load_digits.

Struktur data (isi oleh Data Engineer):
    data_tulisan_tangan/foto/<digit 0-9>/<nama_file>.png
    data_tulisan_tangan/metadata.csv  -> nama_file,digit_sebenarnya,kode_penulis

Jalankan:
    python src/02_uji_tulisan_sendiri.py                       # data asli
    python src/buat_data_demo.py && python src/02_uji_tulisan_sendiri.py --folder data_tulisan_tangan/demo
"""
import os, argparse, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay
from utils import muat_data, buat_model, pasangan_tertukar, HASIL, ROOT
from augmentasi import augmentasi
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from praproses_k4 import gambar_ke_fitur, gambar_ke_fitur_v2, gambar_ke_fitur_v3, GambarKosongError

ap = argparse.ArgumentParser()
ap.add_argument("--folder", default=os.path.join(ROOT, "data_tulisan_tangan"))
ap.add_argument("--ambang", type=float, default=0.80, help="ambang keyakinan sementara")
a = ap.parse_args()

meta_path = os.path.join(a.folder, "metadata.csv")
if not os.path.exists(meta_path):
    sys.exit(f"[!] {meta_path} belum ada. Kumpulkan foto digit & isi metadata.csv dulu "
             "(lihat data_tulisan_tangan/PANDUAN_PENGUMPULAN.md), atau coba data demo.")
meta = pd.read_csv(meta_path)
tag = "demo" if "demo" in a.folder else "asli"

# ---- muat & praproses ----
FUNGSI = {"praproses asli": gambar_ke_fitur, "praproses v2": gambar_ke_fitur_v2, "praproses v3": gambar_ke_fitur_v3}
if meta.empty:
    sys.exit(f"[!] {meta_path} kosong. Jalankan dulu: python src/siapkan_metadata.py")
meta["digit_sebenarnya"] = pd.to_numeric(meta["digit_sebenarnya"], errors="coerce")
meta = meta.dropna(subset=["digit_sebenarnya", "nama_file"]).astype({"digit_sebenarnya": int}).reset_index(drop=True)
FITUR, ok = {}, np.ones(len(meta), dtype=bool)
for nama_ver, fungsi in FUNGSI.items():
    FITUR[nama_ver] = [None] * len(meta)
    for i, r in meta.iterrows():
        p = os.path.join(a.folder, "foto", str(r.digit_sebenarnya), r.nama_file)
        try:
            FITUR[nama_ver][i] = fungsi(p)[0]
        except (GambarKosongError, FileNotFoundError, ValueError, OSError) as e:
            print(f"  lewati {r.nama_file} ({nama_ver}) -> {e}"); ok[i] = False
if not ok.any():
    sys.exit("[!] Tidak ada gambar yang bisa dipraproses. Periksa isi data_tulisan_tangan/foto/<0-9>/.")
meta = meta[ok].reset_index(drop=True)
X1, X2, X3 = (np.array([f for f, k in zip(FITUR[v], ok) if k]) for v in FUNGSI)
y = meta.digit_sebenarnya.values
print(f"[{tag}] {len(meta)} gambar | {meta.kode_penulis.nunique()} penulis | per digit: {np.bincount(y, minlength=10)}")
if tag == "asli":
    if len(meta) < 100 or meta.kode_penulis.nunique() < 10 or np.bincount(y, minlength=10).min() < 10:
        print("[PERINGATAN] Belum memenuhi syarat minimum: >=100 citra, >=10 penulis, >=10 per digit.")

# ---- latih model pada load_digits (train), uji pada tulisan sendiri ----
X_train, X_test, y_train, y_test = muat_data()
hasil, proba_mlp = [], {}
def _mlp_tuning():
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3,
                         max_iter=2000, random_state=42))   # hasil GridSearchCV (03_tuning_augmentasi.py)
Xa, ya = augmentasi(X_train, y_train)
daftar = list(buat_model().items()) + [("MLP tuning", _mlp_tuning()), ("MLP tuning+aug", _mlp_tuning())]
for nama, m in daftar:
    m.fit(*((Xa, ya) if nama.endswith("+aug") else (X_train, y_train)))
    for ver, X in (("praproses asli", X1), ("praproses v2", X2), ("praproses v3", X3)):
        p = m.predict(X)
        hasil.append({"Model": nama, "Praproses": ver,
                      "Akurasi": accuracy_score(y, p),
                      "Macro F1": f1_score(y, p, average="macro", zero_division=0)})
        if nama == "MLP":
            proba_mlp[ver] = (m.predict_proba(X), p)
tabel = pd.DataFrame(hasil).round(4)
print("\n", tabel.to_string(index=False))
tabel.to_csv(os.path.join(HASIL, f"uji_tulisan_sendiri_{tag}.csv"), index=False)

# ---- analisis MLP: per penulis, per digit, keyakinan, pasangan tertukar ----
for ver in ("praproses asli", "praproses v2", "praproses v3"):
    proba, p = proba_mlp[ver]
    conf = proba.max(1); benar = p == y
    print(f"\n=== MLP / {ver} ===")
    print(f"Akurasi {benar.mean():.3f} | keyakinan rata2 benar {conf[benar].mean():.3f}"
          + (f" | salah {conf[~benar].mean():.3f}" if (~benar).any() else ""))
    oto = conf >= a.ambang
    print(f"Ambang {a.ambang}: coverage {oto.mean():.3f}, akurasi bagian otomatis "
          f"{(benar[oto].mean() if oto.any() else float('nan')):.3f}")
    print("Akurasi per penulis:\n", pd.Series(benar).groupby(meta.kode_penulis).mean().round(2).to_string())
    print("Pasangan tertukar:", pasangan_tertukar(y, p))

proba, p = proba_mlp["praproses v3"]
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay.from_predictions(y, p, labels=range(10), ax=ax[0], colorbar=False)
ax[0].set_title(f"MLP pada tulisan sendiri ({tag}, praproses v3)")
ac = pd.Series(p == y).groupby(meta.kode_penulis).mean()
ac.plot.bar(ax=ax[1], color="#2a6fbb"); ax[1].set_ylim(0, 1); ax[1].set_ylabel("Akurasi")
ax[1].set_title("Akurasi per penulis (keadilan antar-penulis)")
plt.tight_layout(); plt.savefig(os.path.join(HASIL, f"uji_tulisan_sendiri_{tag}.png"), dpi=140)

# ---- panel pemeriksaan visual hasil 8x8 (kerja Sabtu 5 Des) ----
n = min(20, len(meta)); idx = np.linspace(0, len(meta) - 1, n).astype(int)
fig, axs = plt.subplots(3, n, figsize=(n * 0.9, 3.4), squeeze=False)
for j, i in enumerate(idx):
    for r, (X, jud) in enumerate(((X1, "asli"), (X2, "v2"), (X3, "v3"))):
        axs[r, j].imshow(X[i].reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
        axs[r, j].axis("off")
    axs[0, j].set_title(f"{y[i]}", fontsize=8)
axs[0, 0].text(-1.5, 4, "asli", ha="right", fontsize=8); axs[1, 0].text(-1.5, 4, "v2", ha="right", fontsize=8); axs[2, 0].text(-1.5, 4, "v3", ha="right", fontsize=8)
plt.savefig(os.path.join(HASIL, f"periksa_visual_8x8_{tag}.png"), dpi=130, bbox_inches="tight")
print("\nTersimpan di results/")