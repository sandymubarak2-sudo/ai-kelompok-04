"""03_tuning_augmentasi.py - 7 Des (mulai): tuning MLP (GridSearchCV) + augmentasi data.
Tabel SEBELUM-SESUDAH, semua dihitung dengan 5-fold CV pada DATA LATIH.
Data uji TIDAK disentuh kecuali dengan --final (dipakai satu kali di akhir proyek).

Jalankan:  python src/03_tuning_augmentasi.py
           python src/03_tuning_augmentasi.py --final      # hanya sekali, di akhir
"""
import os, json, argparse
import numpy as np, pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.base import clone
import joblib
from utils import muat_data, buat_cv, SEED, HASIL, MODEL_DIR
from augmentasi import augmentasi

ap = argparse.ArgumentParser(); ap.add_argument("--final", action="store_true"); a = ap.parse_args()
X_train, X_test, y_train, y_test = muat_data()
cv = buat_cv()


def mlp(**kw):
    p = dict(hidden_layer_sizes=(32,), max_iter=2000, random_state=SEED); p.update(kw)
    return make_pipeline(StandardScaler(), MLPClassifier(**p))


def cv_skor(model, augment=False):
    """CV manual: augmentasi hanya pada fold latih."""
    acc, f1 = [], []
    for tr, va in cv.split(X_train, y_train):
        Xt, yt = X_train[tr], y_train[tr]
        if augment:
            Xt, yt = augmentasi(Xt, yt)
        m = clone(model).fit(Xt, yt)
        p = m.predict(X_train[va])
        acc.append(accuracy_score(y_train[va], p)); f1.append(f1_score(y_train[va], p, average="macro"))
    return np.mean(acc), np.std(acc), np.mean(f1), np.std(f1)


# --- 1) GridSearchCV MLP ---
grid = {"mlpclassifier__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32)],
        "mlpclassifier__alpha": [1e-4, 1e-3, 1e-2, 1e-1],
        "mlpclassifier__learning_rate_init": [1e-3, 5e-3]}
gs = GridSearchCV(mlp(), grid, cv=cv, scoring="f1_macro", n_jobs=-1)
gs.fit(X_train, y_train)
print("Parameter terbaik:", gs.best_params_, f"| CV macro F1 = {gs.best_score_:.4f}")
pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]] \
  .sort_values("rank_test_score").to_csv(os.path.join(HASIL, "gridsearch_mlp.csv"), index=False)
best = {k.replace("mlpclassifier__", ""): v for k, v in gs.best_params_.items()}

# --- 2) Tabel sebelum-sesudah ---
konf = [("MLP awal (32)", mlp(), False),
        ("MLP awal + augmentasi", mlp(), True),
        ("MLP tuning (GridSearchCV)", mlp(**best), False),
        ("MLP tuning + augmentasi", mlp(**best), True)]
baris = []
for nama, m, aug in konf:
    am, asd, fm, fsd = cv_skor(m, aug)
    baris.append({"Konfigurasi": nama, "Akurasi CV": am, "±": asd, "Macro F1 CV": fm, "± F1": fsd})
    print(f"{nama:28s} acc={am:.4f} macroF1={fm:.4f}")
tabel = pd.DataFrame(baris).round(4)
tabel.to_csv(os.path.join(HASIL, "tabel_sebelum_sesudah_tuning_augmentasi.csv"), index=False)

# --- 3) Model untuk dipakai selanjutnya (dilatih pada seluruh data latih) ---
pilih = tabel.sort_values("Macro F1 CV", ascending=False).iloc[0]["Konfigurasi"]
m_akhir, aug_akhir = [(m, ag) for n, m, ag in konf if n == pilih][0]
Xf, yf = augmentasi(X_train, y_train) if aug_akhir else (X_train, y_train)
m_akhir = clone(m_akhir).fit(Xf, yf)
joblib.dump(m_akhir, os.path.join(MODEL_DIR, "mlp_terbaik.joblib"))
ringkas = {"konfigurasi_terpilih": pilih, "parameter_terbaik": {k: str(v) for k, v in best.items()}}

# --- 4) Evaluasi akhir pada data uji: HANYA SEKALI ---
if a.final:
    p = m_akhir.predict(X_test)
    ringkas.update(test_accuracy=float(accuracy_score(y_test, p)),
                   test_macro_f1=float(f1_score(y_test, p, average="macro")))
    print("\n[FINAL] data uji:", ringkas)
_path_ringkasan = os.path.join(HASIL, "ringkasan_tuning.json")
if not a.final and os.path.exists(_path_ringkasan):          # jangan hapus hasil evaluasi akhir yang sudah tercatat
    _lama = json.load(open(_path_ringkasan, encoding="utf-8"))
    for _k in ("test_accuracy", "test_macro_f1"):
        if _k in _lama:
            ringkas[_k] = _lama[_k]
json.dump(ringkas, open(_path_ringkasan, "w"), indent=2, ensure_ascii=False)
if a.final:                                                  # salinan terpisah agar tidak tertimpa
    json.dump({k: ringkas[k] for k in ("konfigurasi_terpilih", "test_accuracy", "test_macro_f1")},
              open(os.path.join(HASIL, "evaluasi_akhir_load_digits.json"), "w"), indent=2, ensure_ascii=False)
print("Model terpilih:", pilih)