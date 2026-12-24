"""r17 for windows with Earth lines, r11-style photon-scaled clipping for windows without (where T division leaves a clean spectrum). Telluric co-fit: instead of throwing away the pixels near the Earth's lines, the model is B(x) = P(x) * A(x-v) * T(x-v)^-a * T(x)^b
(remove the atmosphere seen in A at its own pixels, put back the atmosphere of night B; the depth factors a, b are fitted because the
depth varies between nights). Joint Gauss-Newton for continuum (cubic), v, a, b; equal weights, 4-sigma clipping; only pixels in
very deep Earth lines (T<0.4) are dropped. Windows without Earth lines reduce to r11."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d
STEP, CLIP = 800., 4.
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def start(A, B, m):
    n = len(A); a, b = (1 - flat(A)) * m, (1 - flat(B)) * m; a, b = a - a[m > 0].mean() * m, b - b[m > 0].mean() * m
    c = np.fft.irfft(np.conj(np.fft.rfft(a, 2 * n)) * np.fft.rfft(b, 2 * n), 2 * n); mm = np.fft.irfft(np.conj(np.fft.rfft(m, 2 * n)) * np.fft.rfft(m, 2 * n), 2 * n)
    L = np.arange(-90, 91); q = c[L] / np.maximum(mm[L], n * .2); return float(L[q.argmax()])
def solve(A, B, lT, v, good, clip=CLIP, it=20, scaled=False):
    n = len(A); x = np.arange(n, dtype=float); fA = CubicSpline(x, A); gA = fA.derivative(); fL = CubicSpline(x, lT); gL = fL.derivative()
    X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, 3); m = np.ones(n, bool); gi = good.astype(float); a = b = 1.
    for k in range(it):
        xs = x - v; ok = (xs >= 2) & (xs <= n - 3) & m & good & (np.interp(xs, x, gi) > .999)
        Av, Ad, Lv, Ld = fA(xs), gA(xs), fL(xs), gL(xs); E = np.exp(-a * Lv + b * lT); S = Av * E
        w = ok.astype(float); c = np.linalg.lstsq(X * S[:, None] * w[:, None], B * w, rcond=None)[0]; P = X @ c; M = P * S
        J = np.c_[X * S[:, None], P * E * (-Ad + a * Av * Ld), -M * Lv, M * lT] * w[:, None]; r = (B - M) * w
        sol = np.linalg.lstsq(J, r, rcond=None)[0]; s = float(np.clip(sol[-3], -2, 2)); v += s
        a = float(np.clip(a + sol[-2], 0, 2)); b = float(np.clip(b + sol[-1], 0, 2))
        if clip and k >= 3:
            rr = (B - M) / (np.sqrt(np.maximum(B + np.abs(M), .05)) if scaled else 1); sg = 1.4826 * np.median(np.abs(rr[ok])); m = np.abs(rr) < clip * sg
        if abs(s) < 1e-5 and k > 5: break
    return v
def estimate(A, B, T):
    good0 = np.convolve(T < .995, np.ones(5), "same") == 0
    if good0.all() or good0.mean() < .35:                          # no Earth lines, or too many to model safely: plain r11 behaviour
        good = good0 if good0.mean() >= .35 else np.ones(len(A), bool); lT = np.zeros(len(A))
        if good0.mean() >= .35: Tc = np.maximum(T, .3); A, B = A / Tc, B / Tc
        return solve(A, B, lT, start(A, B, good.astype(float)), good, scaled=True) * STEP
    v0 = start(A / np.maximum(T, .3), B / np.maximum(T, .3), good0.astype(float))
    good = np.convolve(T < .4, np.ones(3), "same") == 0; lT = np.log(np.maximum(T, .05))
    return solve(A, B, lT, v0, good) * STEP
