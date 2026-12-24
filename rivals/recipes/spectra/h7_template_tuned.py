"""Template matching as strong as I could make it, tuned WITH the true velocities of the development stars: atmosphere masked (not bridged), light smoothing (0.7 pixel) against sub-pixel locking, cubic continuum ratio, photon-noise weights."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, minimum_filter1d, percentile_filter
STEP = 800.
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def start(A, B): n = len(A); a, b = 1 - flat(A), 1 - flat(B); a, b = a - a.mean(), b - b.mean(); c = np.fft.irfft(np.conj(np.fft.rfft(a, 2 * n)) * np.fft.rfft(b, 2 * n), 2 * n); L = np.arange(-90, 91); q = c[L] / (1 - np.abs(L) / n); return float(L[q.argmax()])
def estimate(A, B, T):
    n = len(A); x = np.arange(n, dtype=float); ga = minimum_filter1d((T > .995).astype(float), 5); ga = ga if ga.mean() > .35 else np.ones(n); k = ga > 0; a, b = np.interp(x, x[k], A[k]), np.interp(x, x[k], B[k]); v = start(a, b); a, b = gaussian_filter1d(a, .7), gaussian_filter1d(b, .7); f = CubicSpline(x, a); g = f.derivative(); X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, 3)
    for i in range(14):
        p = x - v; ok = (p >= 2) & (p <= n - 3) & (np.interp(p, x, ga, 0, 0) > .99) & k
        if ok.sum() < 60: break
        P = f(p); w = np.sqrt(ok / np.maximum(np.abs(P) + np.abs(b), .05)); C = X @ np.linalg.lstsq((X * P[:, None]) * w[:, None], b * w, rcond=None)[0]; s = float(np.clip(np.linalg.lstsq(np.c_[X * P[:, None], -g(p) * C] * w[:, None], (b - C * P) * w, rcond=None)[0][-1], -2, 2)); v += s
        if abs(s) < 1e-5 and i > 4: break
    return v * STEP
