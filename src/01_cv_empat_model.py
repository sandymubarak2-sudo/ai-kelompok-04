"""01_cv_empat_model.py - L4 Progres 1 (6 Des): tabel 5-fold CV empat model,
confusion matrix, contoh citra salah, dan pasangan digit paling tertukar.

Jalankan:  python src/01_cv_empat_model.py
"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate
from sklearn.metrics import (ConfusionMatrixDisplay, f1_score, accuracy_score,
                             classification_report)
import joblib
from utils import muat_data, buat_model, buat_cv, pasangan_tertukar, HASIL, MODEL_DIR


def format_tabel_md(df: pd.DataFrame) -> str:
    """Render DataFrame ke tabel Markdown jika tabulate tersedia; fallback ke format teks."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return df.to_string(index=False)


X_train, X_test, y_train, y_test = muat_data()
print("Jumlah latih/uji:", len(X_train), "/", len(X_test),
      "| per kelas (latih):", np.bincount(y_train))

# ---- 5-fold CV pada data LATIH (data uji tidak disentuh) ----
cv, baris = buat_cv(), []
models = buat_model()
for nama, m in models.items():
    h = cross_validate(m, X_train, y_train, cv=cv, scoring=["accuracy", "f1_macro"])
    baris.append({"Model": nama,
                  "Accuracy (mean)": h["test_accuracy"].mean(),
                  "Accuracy (std)": h["test_accuracy"].std(),
                  "Macro F1 (mean)": h["test_f1_macro"].mean(),
                  "Macro F1 (std)": h["test_f1_macro"].std()})
    print(f"{nama:13s} acc={h['test_accuracy'].mean():.3f}±{h['test_accuracy'].std():.3f}  "
          f"macroF1={h['test_f1_macro'].mean():.3f}±{h['test_f1_macro'].std():.3f}")
tabel = pd.DataFrame(baris).round(4)
tabel.to_csv(os.path.join(HASIL, "tabel_cv_empat_model.csv"), index=False)
with open(os.path.join(HASIL, "tabel_cv_empat_model.md"), "w", encoding="utf-8") as f:
    f.write(format_tabel_md(tabel))

# ---- MLP: latih pada seluruh data latih, evaluasi pada data uji (UJI PERTAMA / referensi) ----
mlp = models["MLP"].fit(X_train, y_train)
pred = mlp.predict(X_test)
salah = np.where(pred != y_test)[0]
print(f"\nMLP data uji: acc={accuracy_score(y_test, pred):.4f} "
      f"macroF1={f1_score(y_test, pred, average='macro'):.4f} | salah {len(salah)} dari {len(y_test)}")
print("Pasangan paling tertukar (benar->prediksi, jumlah):", pasangan_tertukar(y_test, pred))
with open(os.path.join(HASIL, "laporan_klasifikasi_mlp_awal.txt"), "w") as f:
    f.write(classification_report(y_test, pred, digits=3))

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax[0], colorbar=False)
ax[0].set_title("Confusion matrix MLP (data uji load_digits)")
n = min(8, len(salah))
if n:
    grid = np.hstack([X_test[i].reshape(8, 8) for i in salah[:n]])
    ax[1].imshow(grid, cmap="gray_r")
    ax[1].set_title("Salah (benar→prediksi): " +
                    ", ".join(f"{y_test[i]}→{pred[i]}" for i in salah[:n]), fontsize=9)
ax[1].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(HASIL, "analisis_kesalahan.png"), dpi=150)

joblib.dump(mlp, os.path.join(MODEL_DIR, "mlp_awal.joblib"))
json.dump({"mlp_test_accuracy": float(accuracy_score(y_test, pred)),
           "mlp_test_macro_f1": float(f1_score(y_test, pred, average="macro")),
           "mlp_salah": int(len(salah))},
          open(os.path.join(HASIL, "ringkasan_mlp_awal.json"), "w"), indent=2)
print("\nOutput tersimpan di folder results/")