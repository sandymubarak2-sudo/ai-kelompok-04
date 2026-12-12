"""praproses_k4.py - mengubah foto/gambar digit menjadi format load_digits (8x8, skala 0-16).

Berisi:
  gambar_ke_fitur()      : fungsi ASLI dari panduan (dipertahankan sebagai pembanding)
  array_ke_fitur_v2()    : versi praproses dari PIL.Image (8x8, skala 0-16)
  gambar_ke_fitur_v2()   : pembungkus path file untuk array_ke_fitur_v2()
"""
import numpy as np
from PIL import Image, ImageOps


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
    kecil = Image.fromarray(kanvas).resize((8, 8), Image.Resampling.LANCZOS)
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


def _rata_kanan_putih(img):
    """Gabungkan transparansi ke latar putih agar tidak menjadi hitam saat konversi."""
    if img.mode in ("RGBA", "LA") or ("transparency" in img.info):
        rgba = img.convert("RGBA")
        latar = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(latar, rgba).convert("RGB")
    return img.convert("RGB")


def _pusat_massa(arr):
    """Hitung titik pusat massa (cy, cx) untuk array non-negatif."""
    total = float(arr.sum())
    if total <= 0:
        return arr.shape[0] / 2.0, arr.shape[1] / 2.0
    ys, xs = np.indices(arr.shape, dtype=float)
    cy = float((ys * arr).sum() / total)
    cx = float((xs * arr).sum() / total)
    return cy, cx


def array_ke_fitur_v2(img, tebal=None, margin_rasio=0.12, kontras_min=25):
    """img: PIL.Image. Mengembalikan array (1, 64) skala 0-16."""
    img_rgb = _rata_kanan_putih(img)
    gray = np.array(ImageOps.grayscale(img_rgb))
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

    # Ketebalan adaptif: goresan tipis ditebalkan; goresan tebal dibiarkan.
    if tebal is None:
        lebar = (arr > 0).sum() / max(arr.shape)
        tebal = 1 if lebar / max(arr.shape) < 0.10 else 0
    if tebal > 0:
        arr = _dilasi(arr, tebal)

    sisi_dasar = max(arr.shape)
    margin = max(2, int(round(sisi_dasar * margin_rasio)))
    sisi = sisi_dasar + 2 * margin
    kanvas = np.zeros((sisi, sisi), dtype=np.uint8)

    cy, cx = _pusat_massa(arr.astype(float))
    y0 = int(round((sisi / 2.0) - cy))
    x0 = int(round((sisi / 2.0) - cx))
    y0 = max(0, min(sisi - arr.shape[0], y0))
    x0 = max(0, min(sisi - arr.shape[1], x0))
    kanvas[y0:y0 + arr.shape[0], x0:x0 + arr.shape[1]] = arr

    kecil = Image.fromarray(kanvas).resize((8, 8), Image.Resampling.LANCZOS)
    fitur = np.array(kecil, dtype=float) * (16.0 / 255.0)
    return np.clip(fitur, 0.0, 16.0).reshape(1, -1)


def gambar_ke_fitur_v2(path, **kw):
    return array_ke_fitur_v2(Image.open(path), **kw)
# --------------------------------------------------------------------------
# VERSI v3: meniru cara load_digits dibuat (bitmap biner -> hitung piksel per blok)
# --------------------------------------------------------------------------
from scipy import ndimage as ndi

LEBAR_GORESAN_TARGET = 5.0   # lebar goresan dalam satuan grid 32x32 (dicocokkan dengan sebaran fitur load_digits)
UKURAN_DIGIT = 56            # sisi terpanjang digit pada kanvas kerja 64x64 (= 2x grid 32x32)
_KUAT = np.ones((3, 3), dtype=bool)


def _lebar_goresan(m):
    """Perkiraan lebar goresan = 2 * luas / keliling (benar untuk goresan panjang yang tipis)."""
    luas = int(m.sum())
    tepi = m & ~ndi.binary_erosion(m, structure=_KUAT, border_value=0)
    return 2.0 * luas / max(int(tepi.sum()), 1)


def array_ke_fitur_v3(img, lebar_target=LEBAR_GORESAN_TARGET, kontras_min=25):
    """img: PIL.Image. Mengembalikan array (1, 64) skala 0-16 (rata-rata piksel biner per blok x 16)."""
    gray = np.array(ImageOps.grayscale(_rata_kanan_putih(img)))
    if int(gray.max()) - int(gray.min()) < kontras_min:
        raise GambarKosongError("Gambar kosong / kontras terlalu rendah.")

    # 1) Biner: goresan = True. Intensitas asli foto TIDAK dipakai (itulah penyebab fitur redup di v2).
    sinyal = gray if np.median(gray) < 128 else 255 - gray
    m = sinyal > _otsu(sinyal)
    if m.mean() > 0.5:                      # foreground dominan -> polaritas terbalik
        m = ~m

    # 2) Buang bintik kecil agar kotak pemotong tidak melebar karena noise.
    label, n = ndi.label(m, structure=_KUAT)
    if n == 0:
        raise GambarKosongError("Tidak ditemukan goresan digit.")
    luas = ndi.sum(m, label, np.arange(1, n + 1))
    m = np.isin(label, np.nonzero(luas >= max(10, 0.02 * luas.sum()))[0] + 1)
    if m.sum() < 5:
        raise GambarKosongError("Tidak ditemukan goresan digit.")

    # 3) Potong area digit, skala sisi terpanjang ke UKURAN_DIGIT (aspek dipertahankan), taruh di tengah kanvas.
    ys, xs = np.nonzero(m)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    tinggi, lebar = m.shape
    k = UKURAN_DIGIT / max(tinggi, lebar)
    nh, nw = max(1, round(tinggi * k)), max(1, round(lebar * k))
    kecil = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((nw, nh), Image.Resampling.BILINEAR)) > 50
    sisi_kerja = 96
    kv = np.zeros((sisi_kerja, sisi_kerja), dtype=bool)
    y0, x0 = (sisi_kerja - nh) // 2, (sisi_kerja - nw) // 2
    kv[y0:y0 + nh, x0:x0 + nw] = kecil

    # 4) Normalisasi ketebalan: tebalkan goresan tipis / tipiskan goresan tebal ke lebar target (jarak Euclid).
    for _ in range(2):
        r = (lebar_target * 2 - _lebar_goresan(kv)) / 2.0     # kanvas kerja = 2x grid 32x32
        if r > 0.25:
            kv = ndi.distance_transform_edt(~kv) <= r
        elif r < -0.25:
            kv = ndi.distance_transform_edt(kv) > -r
        else:
            break

    # 5) Ambil jendela 64x64 di sekitar digit, lalu hitung rata-rata per blok 8x8 piksel -> 8x8 fitur, skala 0-16.
    ys, xs = np.nonzero(kv)
    if len(ys) == 0:
        raise GambarKosongError("Tidak ditemukan goresan digit.")
    a = max(0, min(sisi_kerja - 64, (ys.min() + ys.max()) // 2 - 32))
    b = max(0, min(sisi_kerja - 64, (xs.min() + xs.max()) // 2 - 32))
    jendela = kv[a:a + 64, b:b + 64].astype(float)
    return (jendela.reshape(8, 8, 8, 8).mean(axis=(1, 3)) * 16.0).reshape(1, -1)


def gambar_ke_fitur_v3(path, **kw):
    return array_ke_fitur_v3(Image.open(path), **kw)
