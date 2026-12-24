# Full forward model: axis shift and stretch, brightness, volume fractions and a smooth background fitted together by robust Gauss-Newton iteration
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


def estimate(y, w, P, W):
    y = np.asarray(y, float)
    n = np.arange(w.size, dtype=float)
    k = np.where(w > 330)[0]
    x = 2 * (n[k] - n[k[0]]) / (n[k[-1]] - n[k[0]]) - 1
    R = np.vstack([P, W]).astype(float)
    dark = np.median(R[4][w < 270])
    R = gaussian_filter1d(R - dark, 0.7, axis=1)
    t = gaussian_filter1d(y - dark, 0.7)[k]
    spl = CubicSpline(n, R, axis=1)
    dsp = spl.derivative()
    B = 50 * np.polynomial.chebyshev.chebvander(x, 4)
    v = 64 + 0.3 * np.maximum(R.mean(0)[k], 0)
    sh = np.zeros(2)
    u = np.ones(k.size)
    for it in range(10):
        pos = n[k] + sh[0] + sh[1] * x
        S = spl(pos).T
        if it == 0:
            c = np.array([.2] * 5)
        g = dsp(pos).T @ c
        A = np.column_stack([S, B, g, g * x])
        q = np.sqrt(u / v)
        # weak priors: background terms and shift are small
        pr = np.diag(np.r_[np.zeros(5), np.full(5, 0.05), 1.0, 1.0])
        rhs = np.r_[np.zeros(10), -sh]
        z = np.linalg.lstsq(np.vstack([A * q[:, None], pr]), np.r_[t * q, rhs], rcond=None)[0]
        r = t - A @ z
        c = z[:5]
        sh = np.clip(sh + np.clip(z[10:], -.7, .7), -2, 2)
        e = r / np.sqrt(v)
        e /= 1.4826 * np.median(np.abs(e)) + 1e-9
        u = np.where(np.abs(e) < 4.7, (1 - (e / 4.7) ** 2) ** 2, 0)
    return np.clip(c[:4] / max(c.sum(), 0.2), 0, 1)
