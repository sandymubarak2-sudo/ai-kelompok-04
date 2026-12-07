"""praproses_k4.py - mengubah foto/gambar digit menjadi format load_digits (8x8, skala 0-16).

Berisi:
  gambar_ke_fitur()      : fungsi ASLI dari panduan (dipertahankan sebagai pembanding)
  gambar_ke_fitur_v2()   : versi perbaikan praproses (Tahap perbaikan, 8 Des):
                           - threshold otomatis (Otsu) menggantikan nilai tetap 60
                           - deteksi latar gelap/terang otomatis (skenario uji 5)
                           - penebalan garis (dilasi) agar mirip ketebalan load_digits
                           - validasi gambar kosong (skenario uji 3)
"""
import numpy as np
from PIL import Image, ImageOps, ImageFilter


class GambarKosongError(ValueError):
    """Dilempar jika gambar tidak memuat goresan digit."""


# --------------------------------------------------------------------------
# VERSI ASLI (dari panduan)
# --------------------------------------------------------------------------
def gambar_ke_fitur(path):
    img = ImageOps.grayscale(Image.open(path))
    img = ImageOps.invert(img)                       # digit putih di latar hitam
    arr = np.array(img)
    arr[arr < 60] = 0                                # buang noise latar
    ys, xs = np.nonzero(arr)
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # potong area digit
    sisi = max(arr.shape) + 8                        # persegi + margin
    kanvas = np.zeros((sisi, sisi), dtype=np.uint8)
    y0, x0 = (sisi - arr.shape[0]) // 2, (sisi - arr.shape[1]) // 2
    kanvas[y0:y0 + arr.shape[0], x0:x0 + arr.shape[1]] = arr
    kecil = Image.fromarray(kanvas).resize((8, 8), Image.LANCZOS)
    fitur = np.array(kecil, dtype=float) / 255 * 16  # skala 0-16 seperti load_digits
    return fitur.reshape(1, -1)


# --------------------------------------------------------------------------
# VERSI PERBAIKAN
# --------------------------------------------------------------------------
def _otsu(arr):
    """Ambang Otsu sederhana untuk citra uint8."""
    hist = np.bincount(arr.ravel(), minlength=256).astype(float)
    total = arr.size
    sum_all = np.dot(np.arange(256), hist)
    w_b, sum_b, best, thr = 0.0, 0.0, 0.0, 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b, m_f = sum_b / w_b, (sum_all - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > best:
            best, thr = between, t
    return thr


def _dilasi(arr, iterasi=1):
    """Dilasi 3x3 tanpa dependensi tambahan (menebalkan goresan)."""
    out = arr.copy()
    for _ in range(iterasi):
        p = np.pad(out, 1)
        tumpuk = [p[dy:dy + out.shape[0], dx:dx + out.shape[1]]
                  for dy in range(3) for dx in range(3)]
        out = np.max(tumpuk, axis=0)
    return out


def array_ke_fitur_v2(img, tebal=None, margin_rasio=0.05, kontras_min=25):
    """img: PIL.Image. Mengembalikan array (1, 64) skala 0-16."""
    gray = np.array(ImageOps.grayscale(img))
    if gray.max() - gray.min() < kontras_min:
        raise GambarKosongError("Gambar kosong / kontras terlalu rendah.")

    # Deteksi polaritas: latar = nilai median. Digit = sisi minoritas.
    if np.median(gray) < 128:           # latar gelap (digit putih) -> sudah benar
        sinyal = gray
    else:                               # latar terang (digit gelap) -> invert
        sinyal = 255 - gray
    thr = _otsu(sinyal)
    biner = np.where(sinyal > thr, sinyal, 0).astype(np.uint8)
    # Jika foreground terlalu dominan (>50% piksel), polaritas kemungkinan terbalik
    if (biner > 0).mean() > 0.5:
        sinyal = 255 - sinyal
        thr = _otsu(sinyal)
        biner = np.where(sinyal > thr, sinyal, 0).astype(np.uint8)

    ys, xs = np.nonzero(biner)
    if len(ys) < 5:
        raise GambarKosongError("Tidak ditemukan goresan digit.")
    arr = biner[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Ketebalan adaptif: perkirakan lebar goresan = luas / panjang sisi terpanjang.
    # Goresan tipis (pena/pensil) ditebalkan; goresan sudah tebal dibiarkan.
    if tebal is None:
        lebar = (arr > 0).sum() / max(arr.shape)
        tebal = 1 if lebar / max(arr.shape) < 0.10 else 0
    if tebal > 0:
        arr = _dilasi(arr, tebal)

    margin = int(max(arr.shape) * margin_rasio) + 1
    sisi = max(arr.shape) + 2 * margin
    kanvas = np.zeros((sisi, sisi), dtype=np.uint8)
    y0, x0 = (sisi - arr.shape[0]) // 2, (sisi - arr.shape[1]) // 2
    kanvas[y0:y0 + arr.shape[0], x0:x0 + arr.shape[1]] = arr

    kecil = Image.fromarray(kanvas).resize((8, 8), Image.LANCZOS)
    fitur = np.array(kecil, dtype=float)
    if fitur.max() > 0:
        fitur = fitur / fitur.max() * 16     # normalisasi: piksel tergelap = 16
    return fitur.reshape(1, -1)


def gambar_ke_fitur_v2(path, **kw):
    return array_ke_fitur_v2(Image.open(path), **kw)
