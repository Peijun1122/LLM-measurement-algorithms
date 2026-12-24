import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def estimate(L, R):
    r0, r1 = 20, 45
    c0, c1 = 20, 45
    w = c1 - c0

    Lf = np.asarray(L, dtype=np.float32)[r0:r1, c0:c1]
    Rf = np.asarray(R, dtype=np.float32)[r0:r1, :]

    Lz = Lf - Lf.mean()
    Lnorm = float(np.sqrt((Lz * Lz).sum()))

    windows = sliding_window_view(Rf, w, axis=1)[:, 24:85, :].transpose(1, 0, 2)
    Wz = windows - windows.mean(axis=(1, 2), keepdims=True)
    Wnorm = np.sqrt((Wz * Wz).sum(axis=(1, 2)))

    num = np.einsum('ij,kij->k', Lz, Wz)
    den = Wnorm * Lnorm + 1e-6
    ncc = num / den

    idx = int(np.argmax(ncc))
    return float(60 - idx)
