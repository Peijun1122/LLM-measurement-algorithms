"""r01 with band-limited (Fourier) interpolation of the template instead of a cubic spline; the window is padded with a smooth cosine bridge so the wrap-around is harmless. Template least squares like h4, but the Earth's lines are not bridged: pixels near them get zero weight (in B at x, in A at x-v),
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
class FS:
    def __init__(s, A, p=512):
        n = len(A); s.n, s.p = n, p; e = np.linspace(0, 1, p); br = A[-1] + (A[0] - A[-1]) * (.5 - .5 * np.cos(np.pi * e))
        z = np.r_[A, br]; s.F = np.fft.rfft(z); s.k = 2j * np.pi * np.fft.rfftfreq(n + p)
    def __call__(s, v):
        ph = s.F * np.exp(-s.k * v); return np.fft.irfft(ph, s.n + s.p)[:s.n], np.fft.irfft(ph * s.k, s.n + s.p)[:s.n]
def solve(A, B, v, good, clip=CLIP, it=15):
    n = len(A); x = np.arange(n, dtype=float); fs = FS(A); X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, 3); m = np.ones(n, bool)
    gi = good.astype(float)
    for k in range(it):
        ga = np.interp(x - v, x, gi) > .999
        ok = (x - v >= 2) & (x - v <= n - 3) & m & good & ga; T, D = fs(v); D = -D; w = 1 / np.maximum(B + np.abs(T), .05); w = np.sqrt(w * ok)
        c = np.linalg.lstsq((X * T[:, None]) * w[:, None], B * w, rcond=None)[0]; P = X @ c; J = np.c_[X * T[:, None], P * D] * w[:, None]; r = (B - P * T) * w
        s = np.linalg.lstsq(J, r, rcond=None)[0][-1]; s = float(np.clip(s, -2, 2)); v += s
        if clip and k >= 3:
            rr = (B - P * T) / np.sqrt(np.maximum(B + np.abs(T), .05)); sg = 1.4826 * np.median(np.abs(rr[ok])); m = np.abs(rr) < clip * sg
        if abs(s) < 1e-5 and k > 5: break
    return v
def estimate(A, B, T):
    good = np.convolve(T < .995, np.ones(5), "same") == 0
    if good.mean() < .35: good = np.ones(len(A), bool)
    else: Tc = np.maximum(T, .3); A, B = A / Tc, B / Tc
    v0 = start(A, B, good.astype(float))
    v1 = solve(A, B, v0, good); v2 = -solve(B, A, -v0, good)
    return .5 * (v1 + v2) * STEP
