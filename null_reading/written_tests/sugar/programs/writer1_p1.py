# Classical least squares: despiked fingerprint region fitted by non-negative amounts of the four stocks, water and a flat offset, then closure to total volume 1
import numpy as np
from scipy.optimize import nnls
from scipy.signal import medfilt


def estimate(y, w, P, W):
    y = np.asarray(y, float)
    m = medfilt(y, 7)
    d = y - m
    s = 1.4826 * np.median(np.abs(d)) + 1e-9
    y = np.where(np.abs(d) > 8 * s, m, y)
    k = (w > 360) & (w < 1800)
    one = np.ones(k.sum())
    A = np.column_stack([P[:, k].T, W[k], one, -one])
    scale = np.linalg.norm(A, axis=0)
    c = nnls(A / scale, y[k])[0] / scale
    return np.clip(c[:4] / max(c[:5].sum(), 1e-9), 0, 1)
