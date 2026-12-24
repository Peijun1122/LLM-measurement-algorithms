"""Half-shift template least squares: A is moved by +v/2 and B by -v/2, so both spectra suffer the same interpolation smoothing
(the fractional offsets are equal and opposite) and the pixel-phase bias of the interpolation cancels. Smooth continuum ratio (cubic),
photon-noise weights from both spectra, 4-sigma clipping, Earth's lines divided out and given zero weight in both frames. Start at the correlation peak."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d
STEP, CLIP = 800., 4.
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def start(A, B, m):
    n = len(A); a, b = (1 - flat(A)) * m, (1 - flat(B)) * m; a, b = a - a[m > 0].mean() * m, b - b[m > 0].mean() * m
    c = np.fft.irfft(np.conj(np.fft.rfft(a, 2 * n)) * np.fft.rfft(b, 2 * n), 2 * n); mm = np.fft.irfft(np.conj(np.fft.rfft(m, 2 * n)) * np.fft.rfft(m, 2 * n), 2 * n)
    L = np.arange(-90, 91); q = c[L] / np.maximum(mm[L], n * .2); return float(L[q.argmax()])
def interp(S):
    f = CubicSpline(np.arange(len(S), dtype=float), S); return f, f.derivative()
def solve(A, B, v, good, clip=CLIP, it=20, deg=3):
    n = len(A); x = np.arange(n, dtype=float); fa, ga = interp(A); fb, gb = interp(B); gi = good.astype(float)
    X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, deg); m = np.ones(n, bool)
    for k in range(it):
        xa, xb = x - v / 2, x + v / 2
        ok = (xa >= 2) & (xa <= n - 3) & (xb >= 2) & (xb <= n - 3) & m & (np.interp(xa, x, gi) > .999) & (np.interp(xb, x, gi) > .999)
        if ok.sum() < 50: break
        Sa, Sb, Da, Db = fa(xa), fb(xb), ga(xa), gb(xb)
        w = np.sqrt(ok / np.maximum(Sa + Sb, .05))
        c = np.linalg.lstsq((X * Sa[:, None]) * w[:, None], Sb * w, rcond=None)[0]; P = X @ c
        r = (Sb - P * Sa) * w; J = np.c_[X * Sa[:, None], -.5 * (Db + P * Da)] * w[:, None]
        s = float(np.clip(np.linalg.lstsq(J, r, rcond=None)[0][-1], -2, 2)); v += s
        if clip and k >= 3:
            rr = (Sb - P * Sa) / np.sqrt(np.maximum(Sa + Sb, .05)); sg = 1.4826 * np.median(np.abs(rr[ok])); m = np.abs(rr) < clip * sg
        if abs(s) < 1e-5 and k > 5: break
    return v
def estimate(A, B, T):
    good = np.convolve(T < .995, np.ones(5), "same") == 0
    if good.mean() < .35: good = np.ones(len(A), bool)
    else: Tc = np.maximum(T, .3); A, B = A / Tc, B / Tc
    return solve(A, B, start(A, B, good.astype(float)), good) * STEP
