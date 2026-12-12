"""Menjalankan seluruh pipeline secara berurutan (+-5 menit): CV -> tulisan sendiri -> tuning -> ambang -> analisis -> tes.
Evaluasi akhir data uji (03 --final) sengaja TIDAK dijalankan di sini: data uji hanya boleh dipakai satu kali."""
import subprocess, sys, os
akar = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(akar, "src")
ada_data = os.path.exists(os.path.join(akar, "data_tulisan_tangan", "metadata.csv"))
if not ada_data:
    print("[info] metadata.csv belum ada -> langkah yang memakai tulisan sendiri dilewati.")

langkah = [("src", "01_cv_empat_model.py")]
if ada_data:
    langkah.append(("src", "02_uji_tulisan_sendiri.py"))
langkah += [("src", "03_tuning_augmentasi.py"), ("src", "04_ambang_keyakinan.py")]   # 04 membaca keluaran 03
if ada_data:
    langkah.append(("src", "05_analisis_tulisan_nyata.py"))
langkah += [("tests", "uji_pemisahan_data.py"), ("tests", "uji_skenario.py"), ("tests", "uji_ketahanan.py")]

for folder, berkas in langkah:
    print(f"\n===== {folder}/{berkas} =====", flush=True)
    r = subprocess.run([sys.executable, berkas], cwd=os.path.join(akar, folder))
    if r.returncode:
        print(f"[!] {berkas} berhenti dengan kode {r.returncode}.")
        sys.exit(r.returncode)
print("\nSelesai. Untuk evaluasi akhir (sekali saja): python src/03_tuning_augmentasi.py --final")