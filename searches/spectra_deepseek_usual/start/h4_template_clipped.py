"""Template matching with outlier rejection (4 robust deviations), the recipe of the specialist pipelines: least squares of the second spectrum against the shifted first one with a smooth continuum ratio (cubic), photon-noise weights, started at the correlation peak."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d
STEP, CLIP = 800., 4.
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def start(A, B): n = len(A); a, b = 1 - flat(A), 1 - flat(B); a, b = a - a.mean(), b - b.mean(); c = np.fft.irfft(np.conj(np.fft.rfft(a, 2 * n)) * np.fft.rfft(b, 2 * n), 2 * n); L = np.arange(-90, 91); q = c[L] / (1 - np.abs(L) / n); return float(L[q.argmax()])
def solve(A, B, v, clip=CLIP, it=12):
    n = len(A); x = np.arange(n, dtype=float); f = CubicSpline(x, A); g = f.derivative(); X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, 3); m = np.ones(n, bool)
    for k in range(it):
        ok = (x - v >= 2) & (x - v <= n - 3) & m; T, D = f(x - v), -g(x - v); w = 1 / np.maximum(B + np.abs(T), .05); w = np.sqrt(w * ok); c = np.linalg.lstsq((X * T[:, None]) * w[:, None], B * w, rcond=None)[0]; P = X @ c; J = np.c_[X * T[:, None], P * D] * w[:, None]; r = (B - P * T) * w; s = np.linalg.lstsq(J, r, rcond=None)[0][-1]; s = float(np.clip(s, -2, 2)); v += s
        if clip and k >= 3: rr = (B - P * T) / np.sqrt(np.maximum(B + np.abs(T), .05)); sg = 1.4826 * np.median(np.abs(rr[ok])); m = np.abs(rr) < clip * sg
        if abs(s) < 1e-5 and k > 5: break
    return v
def cover(S, T):                                            # bridge the lines of the Earth's atmosphere (T below 1) with a straight line; leave the window alone if little else is left
    g = np.convolve(T < .995, np.ones(5), "same") == 0
    return np.interp(np.arange(len(S)), np.flatnonzero(g), S[g]) if g.mean() > .35 else S
def estimate(A, B, T):
    A, B = cover(A, T), cover(B, T); return solve(A, B, start(A, B)) * STEP
