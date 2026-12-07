"""augmentasi.py - augmentasi citra 8x8 (skala 0-16): geser 1 piksel + rotasi kecil.
Hanya dipakai pada DATA LATIH (di dalam tiap fold CV) agar tidak ada kebocoran."""
import numpy as np
from scipy.ndimage import shift as nd_shift, rotate as nd_rotate

GESER = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ROTASI = [-10, 10]


def augmentasi(X, y):
    """X: (n,64). Mengembalikan data asli + 4 geser + 2 rotasi => 7x lipat."""
    Xs, ys = [X], [y]
    for dy, dx in GESER:
        Xs.append(np.array([nd_shift(x.reshape(8, 8), (dy, dx), order=1, mode="constant").ravel() for x in X]))
        ys.append(y)
    for ang in ROTASI:
        Xs.append(np.array([np.clip(nd_rotate(x.reshape(8, 8), ang, reshape=False, order=1,
                                              mode="constant"), 0, 16).ravel() for x in X]))
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)
