import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def estimate(L, R):
    r0, r1 = 20, 45
    c0, c1 = 20, 45
    w = c1 - c0

    Lf = np.asarray(L, dtype=np.float32)[r0:r1, c0:c1]
    Rf = np.asarray(R, dtype=np.float32)[r0:r1, :]

    windows = sliding_window_view(Rf, w, axis=1)[:, 24:85, :].transpose(1, 0, 2)

    cost = np.abs(windows - Lf[None, :, :]).sum(axis=(1, 2))
    idx = int(np.argmin(cost))
    return float(60 - idx)
