"""r01 (masked, T-divided, symmetric template least squares) plus a Wiener filter on both spectra built from their cross power, to quieten the noise of the template at high frequencies.
spectra are divided by T first, and the shift is measured both ways (A->B and B->A) and averaged."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d
STEP, CLIP = 800., 4.
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def start(A, B, m):
    n = len(A); a, b = (1 - flat(A)) * m, (1 - flat(B)) * m; a, b = a - a[m > 0].mean() * m, b - b[m > 0].mean() * m
    c = np.fft.irfft(np.conj(np.fft.rfft(a, 2 * n)) * np.fft.rfft(b, 2 * n), 2 * n); mm = np.fft.irfft(np.conj(np.fft.rfft(m, 2 * n)) * np.fft.rfft(m, 2 * n), 2 * n)
    L = np.arange(-90, 91); q = c[L] / np.maximum(mm[L], n * .2); return float(L[q.argmax()])
def solve(A, B, v, good, clip=CLIP, it=15):
    n = len(A); x = np.arange(n, dtype=float); f = CubicSpline(x, A); g = f.derivative(); X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, 3); m = np.ones(n, bool)
    gi = good.astype(float)
    for k in range(it):
        ga = np.interp(x - v, x, gi) > .999
        ok = (x - v >= 2) & (x - v <= n - 3) & m & good & ga; T, D = f(x - v), -g(x - v); w = 1 / np.maximum(B + np.abs(T), .05); w = np.sqrt(w * ok)
        c = np.linalg.lstsq((X * T[:, None]) * w[:, None], B * w, rcond=None)[0]; P = X @ c; J = np.c_[X * T[:, None], P * D] * w[:, None]; r = (B - P * T) * w
        s = np.linalg.lstsq(J, r, rcond=None)[0][-1]; s = float(np.clip(s, -2, 2)); v += s
        if clip and k >= 3:
            rr = (B - P * T) / np.sqrt(np.maximum(B + np.abs(T), .05)); sg = 1.4826 * np.median(np.abs(rr[ok])); m = np.abs(rr) < clip * sg
        if abs(s) < 1e-5 and k > 5: break
    return v
def wiener(A, B):
    n = len(A); p = 256; a = np.pad(A, p, "reflect"); b = np.pad(B, p, "reflect"); FA, FB = np.fft.rfft(a), np.fft.rfft(b)
    X = np.abs(FA * np.conj(FB)); k = np.arange(len(X)); X = gaussian_filter1d(X, 4); N = np.median(X[k > .6 * len(X)]) * 1.5 + 1e-12
    W = np.clip(1 - N / np.maximum(X, 1e-12), 0, 1); W[0] = 1; W = gaussian_filter1d(W, 2)
    return np.fft.irfft(FA * W, len(a))[p:p + n], np.fft.irfft(FB * W, len(b))[p:p + n]
def estimate(A, B, T):
    good = np.convolve(T < .995, np.ones(5), "same") == 0
    if good.mean() < .35: good = np.ones(len(A), bool)
    else: Tc = np.maximum(T, .3); A, B = A / Tc, B / Tc
    A, B = wiener(A, B); v0 = start(A, B, good.astype(float))
    v1 = solve(A, B, v0, good); v2 = -solve(B, A, -v0, good)
    return .5 * (v1 + v2) * STEP
