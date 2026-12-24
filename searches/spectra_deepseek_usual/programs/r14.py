import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d

STEP = 800.0
CLIP = 4.0


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def flat(S, w=201):
    c = gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"),
                          w / 3.0, mode="nearest")
    return S / np.maximum(c, 1e-9)


def cover(S, T):
    g = np.convolve(T < 0.995, np.ones(5), "same") == 0
    if g.mean() > 0.35 and g.sum() > 20:
        return np.interp(np.arange(len(S)), np.flatnonzero(g), S[g])
    return S


def third_diff_noise(S, T):
    S = np.asarray(S, float)
    d3 = S[3:] - 3.0 * S[2:-1] + 3.0 * S[1:-2] - S[:-3]
    good = (T[3:] > 0.30) & (T[2:-1] > 0.30) & (T[1:-2] > 0.30) & (T[:-3] > 0.30)
    v = d3[good] if good.sum() > 60 else d3
    if v.size < 20:
        return 0.01
    return float(mad(v) / np.sqrt(20.0))


def ccf_start(A, B):
    n = len(A)
    a = 1.0 - flat(A)
    b = 1.0 - flat(B)
    a = a - a.mean()
    b = b - b.mean()
    c = np.fft.irfft(np.conj(np.fft.rfft(a, 2 * n)) *
                     np.fft.rfft(b, 2 * n), 2 * n)
    L = np.arange(-90, 91)
    q = c[L] / (1.0 - np.abs(L) / float(n))
    if not np.isfinite(q).all():
        return 0.0
    return float(L[int(np.argmax(q))])


def solve(A, B, v, clip=CLIP, it=12):
    n = len(A)
    x = np.arange(n, dtype=float)
    f = CubicSpline(x, A)
    g = f.derivative()
    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, 3)
    m = np.ones(n, bool)
    v = float(np.clip(v, -89.0, 89.0))

    for k in range(it):
        pos = x - v
        valid = (pos >= 2.0) & (pos <= n - 3.0)
        ok = valid & m
        if ok.sum() < 80:
            m = np.ones(n, bool)
            ok = valid
        if ok.sum() < 40:
            break

        pc = np.clip(pos, 0.0, n - 1.0)
        Tval = f(pc)
        D = -g(pc)
        base_w = 1.0 / np.maximum(B + np.abs(Tval), 0.05)
        w = np.sqrt(np.maximum(base_w * ok, 0.0))

        M = (X * Tval[:, None]) * w[:, None]
        try:
            c = np.linalg.lstsq(M, B * w, rcond=None)[0]
        except Exception:
            break
        P = X @ c

        J = np.c_[X * Tval[:, None], P * D] * w[:, None]
        r = (B - P * Tval) * w
        try:
            sol = np.linalg.lstsq(J, r, rcond=None)[0]
            dv = float(np.clip(sol[-1], -2.0, 2.0))
        except Exception:
            dv = 0.0
        if not np.isfinite(dv):
            dv = 0.0
        v = float(np.clip(v + dv, -89.0, 89.0))

        if clip and k >= 3:
            rr = (B - P * Tval) / np.sqrt(np.maximum(B + np.abs(Tval), 0.05))
            sel = valid & m
            if sel.sum() < 30:
                sel = valid
            sg = mad(rr[sel]) if sel.sum() else 1.0
            newm = np.abs(rr) < clip * max(sg, 1e-7)
            if (valid & newm).sum() >= 70:
                m = newm

        if abs(dv) < 1e-5 and k > 5:
            break

    return float(np.clip(v, -90.0, 90.0))


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n < 64:
        return 0.0

    A = np.nan_to_num(A, nan=0.01, posinf=1.0, neginf=0.008)
    B = np.nan_to_num(B, nan=0.01, posinf=1.0, neginf=0.008)
    T = np.clip(np.nan_to_num(T, nan=1.0), 0.0, 1.0)

    Araw = np.maximum(A, 0.008)
    Braw = np.maximum(B, 0.008)

    # Estimate photon noise before interpolation across telluric gaps.
    nA = third_diff_noise(Araw, T)
    nB = third_diff_noise(Braw, T)
    noise = max(nA, nB)

    # Common symmetric smoothing preserves any subpixel translation while
    # reducing template noise that biases spline derivatives.  High-SNR
    # spectra are almost untouched; low-SNR spectra get a mild filter.
    sigma = 3.5 * np.sqrt(max(noise - 0.0015, 0.0))
    sigma = float(np.clip(sigma, 0.0, 0.50))

    Ac = cover(Araw, T)
    Bc = cover(Braw, T)

    if sigma > 0.02:
        Ac = gaussian_filter1d(Ac, sigma, mode="nearest")
        Bc = gaussian_filter1d(Bc, sigma, mode="nearest")

    v0 = ccf_start(Ac, Bc)
    v = solve(Ac, Bc, v0)
    return float(np.clip(v, -90.0, 90.0) * STEP)
