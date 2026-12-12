"""05_analisis_tulisan_nyata.py - analisis HASIL model_final pada digit tulisan sendiri (data uji).

HANYA MELAPORKAN. Skrip ini tidak melatih, tidak memilih model, dan tidak mengubah ambang; angka yang dihasilkan
dipakai untuk laporan (docs/08 bagian 4, model card, kajian risiko). Memakai model_final.joblib, praproses v3,
dan ambang dari models/konfigurasi.json - sama dengan aplikasi Flask.

Keluaran: results/analisis_tulisan_nyata.md, results/salah_lolos_asli.csv (prediksi salah yang lolos "otomatis")
Jalankan: python src/05_analisis_tulisan_nyata.py [--folder data_tulisan_tangan]
"""
import os, sys, json, argparse
import numpy as np, pandas as pd, joblib
from collections import Counter
from utils import ROOT, HASIL, MODEL_DIR
from praproses_k4 import gambar_ke_fitur_v3, GambarKosongError

ap = argparse.ArgumentParser()
ap.add_argument("--folder", default=os.path.join(ROOT, "data_tulisan_tangan"))
a = ap.parse_args()

meta_path = os.path.join(a.folder, "metadata.csv")
if not os.path.exists(meta_path):
    sys.exit(f"[!] {meta_path} belum ada. Jalankan dulu: python src/siapkan_metadata.py")
model = joblib.load(os.path.join(MODEL_DIR, "model_final.joblib"))
cfg = json.load(open(os.path.join(MODEL_DIR, "konfigurasi.json"), encoding="utf-8"))
ambang = float(cfg.get("ambang", 0.85))

meta = pd.read_csv(meta_path, dtype={"kode_penulis": str})
baris = []
for _, r in meta.iterrows():
    p = os.path.join(a.folder, "foto", str(int(r.digit_sebenarnya)), r.nama_file)
    try:
        proba = model.predict_proba(gambar_ke_fitur_v3(p))[0]
    except (GambarKosongError, FileNotFoundError, ValueError, OSError) as e:
        print(f"  lewati {r.nama_file}: {e}"); continue
    urut = np.argsort(proba)[::-1]
    baris.append(dict(nama_file=r.nama_file, penulis=r.kode_penulis, digit=int(r.digit_sebenarnya),
                      prediksi=int(model.classes_[urut[0]]), keyakinan=float(proba[urut[0]]),
                      kedua=int(model.classes_[urut[1]]), keyakinan_kedua=float(proba[urut[1]])))
d = pd.DataFrame(baris)
if d.empty:
    sys.exit("[!] Tidak ada gambar yang bisa dipraproses.")
d["benar"] = d.digit == d.prediksi
d["otomatis"] = d.keyakinan >= ambang
n, akurasi = len(d), d.benar.mean()
oto = d[d.otomatis]

keluar = [f"# Analisis tulisan tangan sendiri (model_final, praproses v3, ambang {ambang:.2f})", "",
          f"Citra: **{n}** | penulis: **{d.penulis.nunique()}** | akurasi: **{akurasi:.2f}** ({int(d.benar.sum())}/{n})", ""]

keluar += ["## Ambang keyakinan pada tulisan nyata (hanya pelaporan)", "",
           "| Ambang | Coverage | Akurasi bagian otomatis | Cek manual | Salah lolos |", "|---|---|---|---|---|"]
for t in (0.50, 0.70, 0.80, ambang, 0.90, 0.95, 0.99):
    o = d[d.keyakinan >= t]
    acc = f"{o.benar.mean() * 100:.0f}%" if len(o) else "-"
    tanda = " (terpilih)" if abs(t - ambang) < 1e-9 else ""
    keluar.append(f"| {t:.2f}{tanda} | {len(o) / n * 100:.0f}% | {acc} | {100 - len(o) / n * 100:.0f}% | {int((~o.benar).sum())} dari {len(o)} |")

salah = d[~d.benar]
keluar += ["", "## Akurasi per penulis", "", "| Penulis | Akurasi | Salah lolos otomatis |", "|---|---|---|"]
for pn, g in d.groupby("penulis"):
    keluar.append(f"| {pn} | {g.benar.mean():.2f} | {int(((~g.benar) & g.otomatis).sum())} |")

keluar += ["", "## Akurasi per digit", "", "| Digit | " + " | ".join(str(k) for k in range(10)) + " |", "|---|" + "---|" * 10,
           "| Akurasi | " + " | ".join(f"{d[d.digit == k].benar.mean():.1f}" if (d.digit == k).any() else "-" for k in range(10)) + " |"]

pasangan = Counter(zip(salah.digit, salah.prediksi)).most_common(8)
keluar += ["", "## Pasangan tertukar terbanyak (sebenarnya -> prediksi)", ""] + [f"- {a_} -> {b_}: {c}x" for (a_, b_), c in pasangan]
dist = Counter(d.prediksi)
keluar += ["", "## Sebaran prediksi (tiap digit seharusnya 10x)", "", "| Digit prediksi | " + " | ".join(str(k) for k in range(10)) + " |",
           "|---|" + "---|" * 10, "| Jumlah | " + " | ".join(str(dist.get(k, 0)) for k in range(10)) + " |"]

sl = d[(~d.benar) & d.otomatis].sort_values("keyakinan", ascending=False)
keluar += ["", f"## Salah tetapi lolos otomatis: {len(sl)} dari {len(oto)} prediksi otomatis", ""]
if len(sl):
    keluar += ["| Berkas | Penulis | Sebenarnya | Prediksi | Keyakinan | Kandidat kedua |", "|---|---|---|---|---|---|"]
    keluar += [f"| {r.nama_file} | {r.penulis} | {r.digit} | {r.prediksi} | {r.keyakinan * 100:.1f}% | {r.kedua} ({r.keyakinan_kedua * 100:.1f}%) |"
               for r in sl.itertuples()]
os.makedirs(HASIL, exist_ok=True)
open(os.path.join(HASIL, "analisis_tulisan_nyata.md"), "w", encoding="utf-8").write("\n".join(keluar) + "\n")
sl.round(4).to_csv(os.path.join(HASIL, "salah_lolos_asli.csv"), index=False)
print("\n".join(keluar[:40]))
print("\nTersimpan: results/analisis_tulisan_nyata.md, results/salah_lolos_asli.csv")
