#!/usr/bin/env python3
"""
potong_batch_wa.py - Potong foto tulisan tangan (1 baris "0123456789") menjadi digit satuan.

Alur:
  1) python src/potong_batch_wa.py --bersihkan     -> potong semua foto, simpan crop, buat laporan + lembar review
  2) buka  data_tulisan_tangan/review/*.png        -> cek visual, pindahkan / hapus crop yang salah
  3) python src/siapkan_metadata.py                -> buat metadata.csv
  4) python src/02_uji_tulisan_sendiri.py          -> jalankan evaluasi

Asumsi:
- Satu foto = satu baris angka berurutan 0..9 dari kiri ke kanan (sesuai 10 foto WhatsApp).
  Label digit diambil dari URUTAN posisi, jadi foto yang jumlah komponennya tidak tepat 10
  TIDAK disimpan otomatis (masuk daftar 'perlu review'), supaya tidak ada salah label.
- Satu foto = satu penulis. Kode penulis (P01, P02, ...) dibuat di
  data_tulisan_tangan/pemetaan_penulis.csv. Bila dua foto dari orang yang sama, samakan kodenya di CSV.
- Format nama file: <digit>_<penulis>_<nomor>.png (contoh: 7_P03_2.png), sesuai siapkan_metadata.py.

Data ini HANYA untuk pengujian/evaluasi, bukan untuk melatih model.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

EKSTENSI = {".jpeg", ".jpg", ".png"}


# ----------------------------------------------------------------------------- util
def kunci_urut(p: Path):
    """Urutan alami nama WhatsApp: '...32.jpeg' < '...32 (1).jpeg' < '...32 (2).jpeg' < '...33.jpeg'."""
    m = re.match(r"(.*?)(?: \((\d+)\))?$", p.stem)
    return (m.group(1), int(m.group(2) or 0))


def baca_gray(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # aman untuk path Windows/spasi
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gagal membaca {path}")
    # Normalisasi ukuran supaya parameter morfologi konsisten.
    h, w = img.shape[:2]
    if w != 1600:
        s = 1600 / w
        img = cv2.resize(img, (1600, int(h * s)), interpolation=cv2.INTER_AREA)
    return luruskan(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


# ----------------------------------------------------------------------------- segmentasi
def luruskan(gray: np.ndarray) -> np.ndarray:
    """Putar foto agar garis buku horizontal (koreksi kemiringan hasil jepretan)."""
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((15, 15), np.uint8)), 51)
    d = cv2.subtract(bg, gray)
    biner = (d > max(15, np.percentile(d, 99) * 0.3)).astype(np.uint8) * 255
    w = gray.shape[1]
    segmen = cv2.HoughLinesP(biner, 1, np.pi / 720, threshold=120, minLineLength=w // 3, maxLineGap=25)
    if segmen is None:
        return gray
    sudut = [np.degrees(np.arctan2(y2 - y1, x2 - x1)) for x1, y1, x2, y2 in segmen.reshape(-1, 4)]
    sudut = [a for a in sudut if abs(a) < 15]
    if not sudut:
        return gray
    a = float(np.median(sudut))
    if abs(a) < 0.2:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def topeng_tinta(gray: np.ndarray) -> np.ndarray:
    """Biner: tinta=255. Hilangkan bayangan, garis buku, lalu batasi ke pita baris tulisan."""
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((15, 15), np.uint8)), 51)
    diff = cv2.GaussianBlur(cv2.subtract(bg, gray), (3, 3), 0)
    t = max(np.percentile(diff, 99.5) * 0.5, 20)        # pena jauh lebih gelap dari garis buku
    ink = (diff > t).astype(np.uint8) * 255

    h, w = ink.shape
    garis = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 10, 1)))
    garis = cv2.dilate(garis, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    ink = cv2.subtract(ink, garis)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Pita baris tulisan = baris dengan tinta terpadat (abaikan sisa garis/tepi kertas).
    ink[:, : int(0.04 * w)] = 0
    ink[:, int(0.97 * w):] = 0
    prof = cv2.GaussianBlur(ink.sum(axis=1, dtype=np.float32).reshape(-1, 1), (1, 41), 0).ravel()
    puncak = int(np.argmax(prof))
    ambang = 0.12 * prof[puncak]
    atas, bawah = puncak, puncak
    while atas > 0 and prof[atas - 1] > ambang:
        atas -= 1
    while bawah < h - 1 and prof[bawah + 1] > ambang:
        bawah += 1
    pad = int(0.08 * h) + 20
    mask = np.zeros_like(ink)
    mask[max(atas - pad, 0): bawah + pad, :] = 255
    ink = cv2.bitwise_and(ink, mask)

    # Buang komponen tipis-tinggi di tepi foto (tepi kertas/meja), bukan digit.
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for i in range(1, n):
        x, y, cw, ch, _a = st[i]
        di_tepi = x < 0.12 * w or x + cw > 0.88 * w
        if di_tepi and cw < 0.15 * ch and ch > 0.6 * (bawah - atas):
            ink[lab == i] = 0
    return ink


def _gabung_overlap(kotak):
    berubah = True
    while berubah:
        berubah = False
        kotak.sort(key=lambda b: b[0])
        for i in range(len(kotak) - 1):
            a, b = kotak[i], kotak[i + 1]
            ov = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
            if ov > 0.4 * min(a[2], b[2]):
                x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                kotak[i:i + 2] = [[x0, y0, x1 - x0, y1 - y0]]
                berubah = True
                break
    return kotak


def kotak_digit(ink: np.ndarray, target: int = 10):
    """Kembalikan (daftar kotak (x,y,w,h) terurut kiri->kanan, metode).
    Metode 'komponen' = komponen terhubung + gabung bagian terpisah (loop 8, titik 5);
    cadangan 'proyeksi' = potong di lembah proyeksi kolom bila ada digit yang bersentuhan."""
    h, w = ink.shape
    gabung = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 21)))
    n, _, st, _ = cv2.connectedComponentsWithStats(gabung, connectivity=8)
    kotak = [list(st[i][:4]) for i in range(1, n) if st[i][4] > 0.0004 * h * w]
    if not kotak:
        return [], "kosong"
    tmax = max(b[3] for b in kotak)
    kotak = [b for b in kotak if b[3] >= 0.25 * tmax]
    kotak = _gabung_overlap(kotak)
    if len(kotak) == target:
        return [tuple(int(v) for v in b) for b in kotak], "komponen"
    metode = "komponen"

    # Terlalu banyak: gabungkan dua kotak bertetangga dengan celah horizontal terkecil.
    while len(kotak) > target:
        kotak.sort(key=lambda b: b[0])
        gap = [kotak[i + 1][0] - (kotak[i][0] + kotak[i][2]) for i in range(len(kotak) - 1)]
        i = int(np.argmin(gap))
        a_, b_ = kotak[i], kotak[i + 1]
        x0, y0 = min(a_[0], b_[0]), min(a_[1], b_[1])
        x1, y1 = max(a_[0] + a_[2], b_[0] + b_[2]), max(a_[1] + a_[3], b_[1] + b_[3])
        kotak[i:i + 2] = [[x0, y0, x1 - x0, y1 - y0]]
        metode = "gabung"

    # Terlalu sedikit (digit bersentuhan): pecah kotak terlebar di lembah proyeksi kolomnya.
    while 0 < len(kotak) < target:
        kotak.sort(key=lambda b: b[0])
        i = int(np.argmax([b[2] for b in kotak]))
        x, y, bw, bh = kotak[i]
        if bw < 12:
            break
        prof = ink[y:y + bh, x:x + bw].sum(axis=0, dtype=np.float32)
        prof = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), sigmaX=3).ravel()
        lo, hi = int(bw * 0.25), int(bw * 0.75)
        c = lo + int(np.argmin(prof[lo:hi])) if hi > lo else bw // 2
        bagian = []
        for xa, xb in ((x, x + c), (x + c, x + bw)):
            yy, xx = np.nonzero(ink[y:y + bh, xa:xb])
            if len(xx) == 0:
                continue
            bagian.append([int(xa + xx.min()), int(y + yy.min()),
                           int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)])
        if len(bagian) < 2:
            break
        kotak[i:i + 1] = bagian
        metode = "pecah"
    kotak.sort(key=lambda b: b[0])
    return [tuple(int(v) for v in b) for b in kotak], metode


def crop_persegi(gray, ink, kotak, margin=0.25, ukuran=128):
    """Potong 1 digit: hanya tinta milik digit itu (tetangga & serpihan garis dibuang),
    latar putih, tinta gelap, persegi + margin."""
    x, y, w, h = kotak
    H, W = gray.shape
    milik = np.zeros_like(ink)
    pad = 3
    milik[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad] = \
        ink[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
    # buang serpihan kecil (sisa garis buku) yang jauh lebih kecil dari goresan utama
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(milik, np.ones((9, 9), np.uint8)), connectivity=8)
    if n > 2:
        terbesar = st[1:, 4].max()
        for i in range(1, n):
            if st[i][4] < 0.08 * terbesar:
                milik[lab == i] = 0
    sisi = int(max(w, h) * (1 + 2 * margin))
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = cx - sisi // 2, cy - sisi // 2
    tinta = cv2.dilate(milik, np.ones((3, 3), np.uint8))
    bersih = np.where(tinta > 0, gray, 255).astype(np.uint8)
    kanvas = np.full((sisi, sisi), 255, np.uint8)
    xs0, ys0 = max(x0, 0), max(y0, 0)
    xs1, ys1 = min(x0 + sisi, W), min(y0 + sisi, H)
    kanvas[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = bersih[ys0:ys1, xs0:xs1]
    return cv2.resize(kanvas, (ukuran, ukuran), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- pemetaan penulis
def muat_pemetaan(csv_path: Path, files, reset: bool = False):
    peta = {}
    if csv_path.exists() and not reset:
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                kode = r["kode_penulis"].strip().upper()
                # Otomatis konversi kode lama F01 -> P01 agar cocok dengan siapkan_metadata.py
                if re.fullmatch(r"F\d{2}", kode):
                    kode = "P" + kode[1:]
                peta[r["file_foto"]] = kode
    baru = reset
    for p in files:
        if p.name not in peta:
            dipakai = {int(k[1:]) for k in peta.values() if re.fullmatch(r"P\d{2}", k)}
            n = 1
            while n in dipakai:
                n += 1
            peta[p.name] = f"P{n:02d}"
            baru = True
    if baru or not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file_foto", "kode_penulis"])
            for p in files:
                w.writerow([p.name, peta[p.name]])
    return peta


# ----------------------------------------------------------------------------- review
def lembar_review(folder_foto: Path, folder_review: Path):
    """Satu gambar kontak per digit: semua crop + nama file, untuk cek mata."""
    folder_review.mkdir(parents=True, exist_ok=True)
    for d in range(10):
        berkas = sorted((folder_foto / str(d)).glob("*.png"))
        if not berkas:
            continue
        sel, kolom = 128, 5
        baris = (len(berkas) + kolom - 1) // kolom
        kanvas = np.full((baris * (sel + 22), kolom * sel), 255, np.uint8)
        for i, b in enumerate(berkas):
            im = cv2.imread(str(b), cv2.IMREAD_GRAYSCALE)
            im = cv2.resize(im, (sel, sel))
            r, c = divmod(i, kolom)
            y, x = r * (sel + 22), c * sel
            kanvas[y:y + sel, x:x + sel] = im
            cv2.rectangle(kanvas, (x, y), (x + sel - 1, y + sel - 1), 180, 1)
            cv2.putText(kanvas, b.stem, (x + 4, y + sel + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)
        cv2.imwrite(str(folder_review / f"digit_{d}.png"), kanvas)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="foto_mentah_wa", help="folder foto mentah hasil ekstrak ZIP")
    ap.add_argument("--output", default="data_tulisan_tangan/foto", help="folder tujuan <0-9>/")
    ap.add_argument("--pemetaan", default="data_tulisan_tangan/pemetaan_penulis.csv")
    ap.add_argument("--review", default="data_tulisan_tangan/review", help="folder lembar review + overlay debug")
    ap.add_argument("--pola", default="{digit}_{penulis}_{nomor}.png",
                    help="pola nama file (sesuai siapkan_metadata.py)")
    ap.add_argument("--target", type=int, default=10, help="jumlah digit yang diharapkan per foto")
    ap.add_argument("--bersihkan", action="store_true", help="hapus crop lama di folder output dulu")
    ap.add_argument("--hanya-review", action="store_true", help="tidak memotong; hanya buat ulang lembar review")
    a = ap.parse_args()

    out, rev = Path(a.output), Path(a.review)
    if a.hanya_review:
        lembar_review(out, rev)
        print(f"Lembar review dibuat di {rev}/")
        return 0

    masuk = Path(a.input)
    files = sorted((p for p in masuk.rglob("*") if p.suffix.lower() in EKSTENSI), key=kunci_urut)
    if not files:
        print(f"Tidak ada foto di {masuk}/", file=sys.stderr)
        return 1

    if a.bersihkan:
        for d in range(10):
            for f in (out / str(d)).glob("*.png"):
                f.unlink()
        for f in rev.glob("overlay_*.jpg"):
            f.unlink()
    for d in range(10):
        (out / str(d)).mkdir(parents=True, exist_ok=True)
    rev.mkdir(parents=True, exist_ok=True)

    peta = muat_pemetaan(Path(a.pemetaan), files, reset=a.bersihkan)
    jml, perlu, perlu_cek = 0, [], []
    for p in files:
        gray = baca_gray(p)
        ink = topeng_tinta(gray)
        kotak, metode = kotak_digit(ink, a.target)
        penulis = peta[p.name]

        # overlay debug: kotak + nomor urut
        ov = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for i, (x, y, w, h) in enumerate(kotak):
            cv2.rectangle(ov, (x, y), (x + w, y + h), (0, 160, 0), 2)
            cv2.putText(ov, str(i), (x, max(y - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imwrite(str(rev / f"overlay_{penulis}.jpg"), ov)

        if len(kotak) != a.target:
            perlu.append((p.name, penulis, len(kotak)))
            print(f"[REVIEW] {p.name} ({penulis}): terdeteksi {len(kotak)} digit, harusnya {a.target} "
                  f"-> TIDAK disimpan. Lihat {rev}/overlay_{penulis}.jpg")
            continue

        for d, kt in enumerate(kotak):
            nomor = len(list((out / str(d)).glob(f"{d}_{penulis}_*.png")))
            nama = a.pola.format(digit=d, penulis=penulis, nomor=nomor)
            cv2.imwrite(str(out / str(d) / nama), crop_persegi(gray, ink, kt))
            jml += 1
        tanda = "OK    " if metode == "komponen" else "CEK   "
        if metode != "komponen":
            perlu_cek.append((p.name, penulis))
        print(f"[{tanda}] {p.name} -> {penulis}: {a.target} digit (metode: {metode})")

    lembar_review(out, rev)

    total = sum(len(list((out / str(d)).glob("*.png"))) for d in range(10))
    penulis_unik = {peta[p.name] for p in files if p.name not in {x[0] for x in perlu}}
    print("\n=== RINGKASAN ===")
    print(f"Crop baru: {jml} | total di {out}/: {total} | penulis valid: {len(penulis_unik)}")
    if perlu:
        print(f"Foto perlu review manual: {len(perlu)} -> {[x[1] for x in perlu]}")
    if perlu_cek:
        print(f"Dipotong via cadangan 'proyeksi' (digit bersentuhan), WAJIB dicek mata: {[x[1] for x in perlu_cek]}")
    if total < 100 or len(penulis_unik) < 10:
        print("PERINGATAN: syarat minimal 100 citra dari >=10 penulis BELUM terpenuhi.")
    print(f"Cek visual: {rev}/digit_0.png ... digit_9.png (satu folder digit = satu lembar)")
    print("Ingat: data ini khusus pengujian/evaluasi, jangan dipakai melatih model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())