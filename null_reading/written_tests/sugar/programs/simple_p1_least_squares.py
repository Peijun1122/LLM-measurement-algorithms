# weighted linear least squares: water plus the difference spectra of the four solutions plus a quadratic background, 350 to 1500 cm^-1
import numpy as np
def estimate(y, w, P, W):
    k = (w > 350) & (w < 1500); x = (w[k] - 925) / 575; A = np.c_[(P - W)[:, k].T, W[k], np.ones(k.sum()), x, x * x]; s = 1 / np.sqrt(np.maximum(W[k], 1)); return np.linalg.lstsq(A * s[:, None], y[k] * s, rcond=None)[0][:4]
