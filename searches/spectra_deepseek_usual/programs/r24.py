"""Clipped cubic-spline template matching with telluric bridging and a
conservative symmetric reverse-direction stabilisation."""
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
    """Linearly bridge pixels affected by atmospheric absorption."""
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
    a -= a.mean()
    b -= b.mean()
    N = 2 * n
    c = np.fft.irfft(np.conj(np.fft.rfft(a, N)) * np.fft.rfft(b, N), N)
    L = np.arange(-90, 91)
    q = c[L] / (1.0 - np.abs(L) / float(n))
    q = np.nan_to_num(q, nan=-2.0, posinf=-2.0, neginf=-2.0)
    return float(L[int(np.argmax(q))])


def solve(A, B, v0, clip=CLIP, it=12):
    """Fit shifted A times a smooth cubic continuum ratio to B."""
    n = len(A)
    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, A)
        g = f.derivative()
    except Exception:
        return float(np.clip(v0, -90.0, 90.0)), 1.0

    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, 3)
    mask = np.ones(n, bool)
    v = float(np.clip(v0, -89.0, 89.0))

    for k in range(it):
        pos = x - v
        valid = (pos >= 2.0) & (pos <= n - 3.0)
        ok = valid & mask
        if ok.sum() < 70:
            mask = np.ones(n, bool)
            ok = valid
        if ok.sum() < 40:
            break

        pc = np.clip(pos, 0.0, n - 1.0)
        AS = f(pc)
        dAS = -g(pc)
        var = np.maximum(B + np.abs(AS), 0.05)
        sw = np.sqrt(np.maximum(ok / var, 0.0))

        try:
            c = np.linalg.lstsq((X * AS[:, None]) * sw[:, None], B * sw, rcond=None)[0]
            P = X @ c
        except Exception:
            break

        J = np.c_[X * AS[:, None], P * dAS] * sw[:, None]
        r = (B - P * AS) * sw
        try:
            step = float(np.linalg.lstsq(J, r, rcond=None)[0][-1])
        except Exception:
            step = 0.0
        if not np.isfinite(step):
            step = 0.0
        step = float(np.clip(step, -2.0, 2.0))
        v = float(np.clip(v + step, -89.0, 89.0))

        if clip and k >= 3:
            rr = (B - P * AS) / np.sqrt(var)
            sel = valid & mask
            if sel.sum() < 30:
                sel = valid
            sg = mad(rr[sel]) if sel.sum() else 1.0
            newmask = np.abs(rr) < clip * max(sg, 1e-7)
            if (valid & newmask).sum() >= 60:
                mask = newmask

        if abs(step) < 1e-5 and k > 5:
            break

    pos = x - v
    valid = (pos >= 2.0) & (pos <= n - 3.0)
    ok = valid & mask
    if ok.sum() < 60:
        ok = valid
    pc = np.clip(pos, 0.0, n - 1.0)
    AS = f(pc)
    var = np.maximum(B + np.abs(AS), 0.05)
    sw = np.sqrt(np.maximum(ok / var, 0.0))
    try:
        c = np.linalg.lstsq((X * AS[:, None]) * sw[:, None], B * sw, rcond=None)[0]
        P = X @ c
        rr = (B - P * AS) / np.sqrt(var)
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

    v_start = start(Ac, Bc)
    vf, sf = solve(Ac, Bc, v_start)
    if not np.isfinite(vf):
        vf = v_start
    v = vf

    # The two fittings have opposite template-noise bias.  Use the reverse
    # fit only when it independently converges close to the forward result.
    vr_raw, sr = solve(Bc, Ac, -vf)
    vr = -vr_raw
    if np.isfinite(vr):
        tol = 0.12 if sf > 0.015 else 0.08
        if abs(vr - vf) < tol:
            alpha = 0.5 if sf > 0.012 else 0.35
            v = (1.0 - alpha) * vf + alpha * vr

    return float(np.clip(v, -90.0, 90.0) * STEP)
