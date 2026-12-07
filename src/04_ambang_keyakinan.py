"""04_ambang_keyakinan.py - 8 Des: memilih ambang keyakinan (reject option) dari VALIDASI.

Probabilitas diambil dari cross_val_predict (5-fold) pada DATA LATIH memakai MLP hasil tuning.
Aturan pemilihan: ambang terkecil (coverage terbesar) yang membuat akurasi bagian otomatis >= TARGET.
Data uji tidak dipakai. Model final dilatih pada seluruh data latih dan disimpan untuk aplikasi Flask.

Jalankan: python src/04_ambang_keyakinan.py [--target 0.995]
"""
import os, json, argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from utils import muat_data, buat_cv, SEED, HASIL, MODEL_DIR

ap = argparse.ArgumentParser(); ap.add_argument("--target", type=float, default=0.995)
a = ap.parse_args()
X_train, X_test, y_train, y_test = muat_data()


def model_tuning():  # hasil GridSearchCV (03_tuning_augmentasi.py)
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3,
                         learning_rate_init=1e-3, max_iter=2000, random_state=SEED))


proba = cross_val_predict(model_tuning(), X_train, y_train, cv=buat_cv(), method="predict_proba")
pred, conf = proba.argmax(1), proba.max(1)
benar = pred == y_train
print(f"Validasi (CV): akurasi tanpa reject = {benar.mean():.4f}")

baris = []
for t in np.round(np.arange(0.30, 1.0, 0.01), 2):
    oto = conf >= t
    if oto.sum() == 0: continue
    baris.append({"ambang": t, "coverage": oto.mean(), "akurasi_otomatis": benar[oto].mean(),
                  "persen_cek_manual": 1 - oto.mean(), "salah_lolos": int((~benar[oto]).sum())})
df = pd.DataFrame(baris)
ok = df[df.akurasi_otomatis >= a.target]
pilih = ok.iloc[0] if len(ok) else df.iloc[-1]
print(df[df.ambang.isin([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])].round(4).to_string(index=False))
print(f"\nAmbang terpilih = {pilih.ambang} (target akurasi otomatis >= {a.target}) | "
      f"coverage {pilih.coverage:.3f} | akurasi otomatis {pilih.akurasi_otomatis:.4f} | "
      f"cek manual {pilih.persen_cek_manual*100:.1f}% | salah lolos {int(pilih.salah_lolos)}")
df.round(4).to_csv(os.path.join(HASIL, "ambang_keyakinan_kurva.csv"), index=False)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(df.ambang, df.coverage, label="Coverage (otomatis)", color="#2a6fbb")
ax.plot(df.ambang, df.akurasi_otomatis, label="Akurasi bagian otomatis", color="#c0392b")
ax.axvline(pilih.ambang, ls="--", color="gray"); ax.axhline(a.target, ls=":", color="gray")
ax.set_xlabel("Ambang keyakinan"); ax.set_ylim(0.5, 1.01); ax.legend(); ax.grid(alpha=.3)
ax.set_title("Coverage vs akurasi (validasi CV load_digits)")
plt.tight_layout(); plt.savefig(os.path.join(HASIL, "ambang_keyakinan_kurva.png"), dpi=140)

# model final (dilatih pada seluruh data latih) + konfigurasi untuk aplikasi
model = model_tuning().fit(X_train, y_train)
joblib.dump(model, os.path.join(MODEL_DIR, "model_final.joblib"))
cfg = {"ambang": float(pilih.ambang), "target_akurasi_otomatis": a.target,
       "coverage_validasi": float(pilih.coverage), "akurasi_otomatis_validasi": float(pilih.akurasi_otomatis),
       "praproses": "v2"}
json.dump(cfg, open(os.path.join(MODEL_DIR, "konfigurasi.json"), "w"), indent=2)
json.dump(cfg, open(os.path.join(HASIL, "ambang_terpilih.json"), "w"), indent=2)
print("Tersimpan: models/model_final.joblib, models/konfigurasi.json")
