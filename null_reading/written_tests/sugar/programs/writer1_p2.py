# Derivative spectroscopy: Savitzky-Golay first derivatives remove the background; stock-minus-water derivatives are fitted with bounds, brightness held to 1
import numpy as np
from scipy.signal import savgol_filter, medfilt
from scipy.optimize import lsq_linear


def estimate(y, w, P, W):
    y = np.asarray(y, float)
    m = medfilt(y, 7)
    d = y - m
    s = 1.4826 * np.median(np.abs(d)) + 1e-9
    y = np.where(np.abs(d) > 8 * s, m, y)
    D = lambda a: savgol_filter(a, 13, 2, deriv=1, axis=-1)
    dy, dP, dW = D(y), D(np.asarray(P, float)), D(np.asarray(W, float))
    k = ((w > 390) & (w < 1520)) | ((w > 2800) & (w < 3020))
    A = (dP - dW)[:, k].T
    b = (dy - dW)[k]
    f = lsq_linear(A, b, bounds=(0, 1)).x
    r = b - A @ f                      # one trimming pass for leftover spikes
    g = np.abs(r) < 5 * 1.4826 * np.median(np.abs(r)) + 1e-9
    f = lsq_linear(A[g], b[g], bounds=(0, 1)).x
    return np.clip(f, 0, 1)
