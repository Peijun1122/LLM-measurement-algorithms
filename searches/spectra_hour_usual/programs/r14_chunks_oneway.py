"""r10 with the full-window first pass measured one way only (A onto B). Chunked template least squares: the window is cut into 6 overlapping pieces, each fitted on its own (r07 solver: masked tellurics,
cubic continuum, equal weights, clipping, both directions), and the pieces are combined by an inverse-variance mean after rejecting pieces
more than 3 robust deviations from the median. Protects against joins/artefacts that spoil one piece only."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d
STEP, CLIP = 800., 4.
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def start(A, B, m):
    n = len(A); a, b = (1 - flat(A)) * m, (1 - flat(B)) * m; a, b = a - a[m > 0].mean() * m, b - b[m > 0].mean() * m
    c = np.fft.irfft(np.conj(np.fft.rfft(a, 2 * n)) * np.fft.rfft(b, 2 * n), 2 * n); mm = np.fft.irfft(np.conj(np.fft.rfft(m, 2 * n)) * np.fft.rfft(m, 2 * n), 2 * n)
    L = np.arange(-90, 91); q = c[L] / np.maximum(mm[L], n * .2); return float(L[q.argmax()])
def solve(A, B, v, good, lo=0, hi=None, clip=CLIP, it=15, fg=None):
    """fit B on pixels [lo,hi) against A moved by v; returns v and its formal variance"""
    n = len(A); hi = n if hi is None else hi; x = np.arange(n, dtype=float); f, g = fg if fg else (lambda q: (q, q.derivative()))(CubicSpline(x, A)); xs = x[lo:hi]; Bs = B[lo:hi]
    X = np.polynomial.chebyshev.chebvander(2 * (xs - lo) / max(hi - lo, 1) - 1, 3 if hi - lo > 400 else 1); m = np.ones(hi - lo, bool); gi = good.astype(float); var = np.inf
    for k in range(it):
        ok = (xs - v >= 2) & (xs - v <= n - 3) & m & good[lo:hi] & (np.interp(xs - v, x, gi) > .999)
        if ok.sum() < 30: return v, np.inf
        T, D = f(xs - v), -g(xs - v); w = ok.astype(float)
        c = np.linalg.lstsq(X * T[:, None] * w[:, None], Bs * w, rcond=None)[0]; P = X @ c; J = np.c_[X * T[:, None], P * D] * w[:, None]; r = (Bs - P * T) * w
        sol, *_ = np.linalg.lstsq(J, r, rcond=None); s = float(np.clip(sol[-1], -2, 2)); v += s
        rr = Bs - P * T; sg = 1.4826 * np.median(np.abs(rr[ok]))
        if clip and k >= 3: m = np.abs(rr) < clip * sg
        if abs(s) < 1e-5 and k > 5: break
    try: var = sg ** 2 * np.linalg.inv(J.T @ J)[-1, -1]
    except Exception: var = np.inf
    return v, var
def estimate(A, B, T):
    good = np.convolve(T < .995, np.ones(5), "same") == 0
    if good.mean() < .35: good = np.ones(len(A), bool)
    else: Tc = np.maximum(T, .3); A, B = A / Tc, B / Tc
    v0 = start(A, B, good.astype(float)); n = len(A)
    vf = solve(A, B, v0, good)[0]
    V, W = [], []; fA = CubicSpline(np.arange(n, dtype=float), A); fg = (fA, fA.derivative())
    for lo in range(0, n - 255, 154):
        hi = min(lo + 256, n); v, var = solve(A, B, vf, good, lo, hi, it=8, fg=fg)
        if np.isfinite(var) and var > 0 and abs(v - vf) < 3: V.append(v); W.append(1 / var)
    if len(V) < 3: return vf * STEP
    V, W = np.array(V), np.array(W); md = np.median(V); s = 1.4826 * np.median(np.abs(V - md)) + 1e-3; e = np.sqrt(1 / W)
    k = np.abs(V - md) < 3 * np.maximum(s, e)
    return float(np.sum(V[k] * W[k]) / np.sum(W[k])) * STEP
