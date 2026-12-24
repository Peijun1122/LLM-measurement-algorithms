"""Symmetric template fit: B shifted by -v/2 and A by +v/2 onto a common grid, smooth multiplicative continuum ratio (Chebyshev 3),
photon-noise weights from both spectra, atmospheric lines divided out and their pixels masked (in both frames), robust clipping."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d, binary_dilation
STEP, FLOOR = 800., .1
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def hp(y, g): y = np.log(np.maximum(y, FLOOR)); return (y - gaussian_filter1d(y, 12, mode="nearest")) * g * np.hanning(len(y)) ** .25
def start(a, b, wa, wb):
    n = len(a); p, q = hp(a, wa), hp(b, wb)
    c = np.fft.irfft(np.conj(np.fft.rfft(p, 2 * n)) * np.fft.rfft(q, 2 * n), 2 * n); L = np.arange(-90, 91); qq = c[L] / (1 - np.abs(L) / n); return float(L[qq.argmax()])
def estimate(A, B, T):
    A = np.asarray(A, float); B = np.asarray(B, float); T = np.asarray(T, float); n = len(A); x = np.arange(n, dtype=float)
    bad = binary_dilation(T < .985, iterations=2)
    if bad.mean() > .6: bad = binary_dilation(T < .7, iterations=1)
    Tc = np.maximum(T, .2); a, b = A / Tc, B / Tc; good = (~bad).astype(float)
    v = start(a, b, good, good)
    fa, fb = CubicSpline(x, a), CubicSpline(x, b); da, db = fa.derivative(), fb.derivative()
    X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, 3); m = np.ones(n, bool); P = np.ones(n)
    for k in range(15):
        xa, xb = x - v / 2, x + v / 2
        ok = (xa >= 1) & (xa <= n - 2) & (xb >= 1) & (xb <= n - 2) & m
        ok &= np.interp(xa, x, good) > .99; ok &= np.interp(xb, x, good) > .99
        As, Bs, Da, Db = fa(xa), fb(xb), da(xa), db(xb)
        if k == 0:
            c = np.linalg.lstsq(X[ok] * As[ok, None], Bs[ok], rcond=None)[0]; P = X @ c
        w = np.sqrt(ok / np.maximum(Bs + P * P * As, FLOOR))
        r = Bs - P * As; J = np.c_[X * As[:, None], -(Db + P * Da) / 2]
        s = np.linalg.lstsq(J * w[:, None], r * w, rcond=None)[0]
        P = P + X @ s[:-1]; dv = float(np.clip(s[-1], -2, 2)); v += dv
        if k >= 3:
            rr = (Bs - P * As) * w; sg = 1.4826 * np.median(np.abs(rr[ok])) + 1e-12; m = np.abs((Bs - P * As) / np.sqrt(np.maximum(Bs + P * P * As, FLOOR))) < 4 * sg
        if abs(dv) < 1e-5 and k > 5: break
    return v * STEP
