"""Menjalankan seluruh tahap progres hingga 7 Des secara berurutan (±4 menit)."""
import subprocess, sys, os
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
langkah = ["01_cv_empat_model.py", "03_tuning_augmentasi.py"]
if os.path.exists(os.path.join(src, "..", "data_tulisan_tangan", "metadata.csv")):
    langkah.insert(1, "02_uji_tulisan_sendiri.py")
else:
    print("[info] metadata.csv belum ada -> langkah uji tulisan sendiri dilewati.")
for s in langkah:
    print(f"\n===== {s} =====", flush=True)
    r = subprocess.run([sys.executable, s], cwd=src)
    if r.returncode: sys.exit(r.returncode)
