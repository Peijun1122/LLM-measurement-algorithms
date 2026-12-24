import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d

STEP = 800.0
CLIP = 4.0


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1.0
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def flat(S, w=201):
    w = int(w) | 1
    c = percentile_filter(S, 95, w, mode="nearest")
    c = gaussian_filter1d(c, w / 3.0, mode="nearest")
    return S / np.maximum(c, 1e-9)


def cover(S, T):
    bad = T < 0.995
    good = np.convolve(bad.astype(float), np.ones(5, dtype=float), mode="same") == 0.0
    if good.mean() > 0.35 and good.sum() > 20:
        idx = np.flatnonzero(good)
        return np.interp(np.arange(len(S), dtype=float), idx.astype(float), S[idx])
    return S.copy()


def start(A, B):
    n = len(A)
    a = 1.0 - flat(A)
    b = 1.0 - flat(B)
    a = a - a.mean()
    b = b - b.mean()
    N = 2 * n
    c = np.fft.irfft(np.conj(np.fft.rfft(a, N)) * np.fft.rfft(b, N), N)
    L = np.arange(-90, 91)
    q = c[L] / (1.0 - np.abs(L) / float(n))
    q = np.nan_to_num(q, nan=-2.0, posinf=-2.0, neginf=-2.0)
    return float(L[int(np.argmax(q))])


def solve(A, B, v0, clip=CLIP, it=12):
    n = len(A)
    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, A)
        g = f.derivative()
    except Exception:
        return float(np.clip(v0, -90.0, 90.0)), 1.0

    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, 3)
    m = np.ones(n, bool)
    v = float(np.clip(v0, -89.0, 89.0))

    for k in range(it):
        pos = x - v
        valid = (pos >= 2.0) & (pos <= n - 3.0)
        ok = valid & m
        if ok.sum() < 70:
            m = np.ones(n, bool)
            ok = valid
        if ok.sum() < 40:
            break

        pc = np.clip(pos, 0.0, n - 1.0)
        T = f(pc)
        D = -g(pc)
        var = np.maximum(B + np.abs(T), 0.05)
        sw = np.sqrt(np.maximum(ok / var, 0.0))

        try:
            c = np.linalg.lstsq((X * T[:, None]) * sw[:, None], B * sw, rcond=None)[0]
            P = X @ c
        except Exception:
            break

        J = np.c_[X * T[:, None], P * D] * sw[:, None]
        r = (B - P * T) * sw
        try:
            s = float(np.linalg.lstsq(J, r, rcond=None)[0][-1])
        except Exception:
            s = 0.0
        if not np.isfinite(s):
            s = 0.0
        s = float(np.clip(s, -2.0, 2.0))
        v = float(np.clip(v + s, -89.0, 89.0))

        if clip and k >= 3:
            rr = (B - P * T) / np.sqrt(var)
            sel = valid & m
            if sel.sum() < 30:
                sel = valid
            sg = mad(rr[sel]) if sel.sum() else 1.0
            newm = np.abs(rr) < clip * max(sg, 1e-7)
            if (valid & newm).sum() >= 60:
                m = newm

        if abs(s) < 1e-5 and k > 5:
            break

    pos = x - v
    valid = (pos >= 2.0) & (pos <= n - 3.0)
    ok = valid & m
    if ok.sum() < 60:
        ok = valid
    pc = np.clip(pos, 0.0, n - 1.0)
    T = f(pc)
    var = np.maximum(B + np.abs(T), 0.05)
    sw = np.sqrt(np.maximum(ok / var, 0.0))
    try:
        c = np.linalg.lstsq((X * T[:, None]) * sw[:, None], B * sw, rcond=None)[0]
        P = X @ c
        rr = (B - P * T) / np.sqrt(var)
        sg = mad(rr[ok]) if ok.sum() >= 20 else 1.0
    except Exception:
        sg = 1.0

    return float(np.clip(v, -89.0, 89.0)), float(max(sg, 1e-7))


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n < 64:
        return 0.0

    A = np.maximum(np.nan_to_num(A, nan=0.01, posinf=1.0, neginf=0.008), 0.008)
    B = np.maximum(np.nan_to_num(B, nan=0.01, posinf=1.0, neginf=0.008), 0.008)
    T = np.clip(np.nan_to_num(T, nan=1.0), 0.0, 1.0)

    Ac = cover(A, T)
    Bc = cover(B, T)

    v0 = start(Ac, Bc)
    vf, sf = solve(Ac, Bc, v0)
    if not np.isfinite(vf):
        vf = v0
    v = vf

    # Only when photon noise makes A a noticeably noisy template, also fit
    # with B as template; average only if the two independent directions agree.
    if sf > 0.006:
        vr_raw, sr = solve(Bc, Ac, -vf)
        vr = -vr_raw
        if np.isfinite(vr):
            diff = abs(vr - vf)
            tol = 0.12 if sf > 0.015 else 0.08
            if diff < tol:
                # Larger residual scale means averaging is more beneficial.
                alpha = 0.5 if sf > 0.012 else 0.35
                v = (1.0 - alpha) * vf + alpha * vr

    return float(np.clip(v, -90.0, 90.0) * STEP)
