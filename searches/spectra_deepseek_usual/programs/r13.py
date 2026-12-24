import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d

STEP = 800.0
CLIP = 4.0


def flat(S, w=201):
    c = gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"),
                          w / 3.0, mode="nearest")
    return S / np.maximum(c, 1e-9)


def cover(S, T):
    g = np.convolve(T < 0.995, np.ones(5), "same") == 0
    if g.mean() > 0.35 and g.sum() > 20:
        return np.interp(np.arange(len(S)), np.flatnonzero(g), S[g])
    return S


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


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def solve_dir(template, target, v0, clip=CLIP, it=12):
    n = len(template)
    x = np.arange(n, dtype=float)
    f = CubicSpline(x, template)
    g = f.derivative()
    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, 3)
    m = np.ones(n, bool)
    v = float(np.clip(v0, -89.0, 89.0))
    P = np.ones(n)
    Tval = np.ones(n)
    valid = np.ones(n, bool)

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
        base_w = 1.0 / np.maximum(target + np.abs(Tval), 0.05)
        w = np.sqrt(np.maximum(base_w * ok, 0.0))

        M = (X * Tval[:, None]) * w[:, None]
        try:
            c = np.linalg.lstsq(M, target * w, rcond=None)[0]
        except Exception:
            break
        P = X @ c

        J = np.c_[X * Tval[:, None], P * D] * w[:, None]
        r = (target - P * Tval) * w
        try:
            sol = np.linalg.lstsq(J, r, rcond=None)[0]
            dv = float(np.clip(sol[-1], -2.0, 2.0))
        except Exception:
            dv = 0.0

        if not np.isfinite(dv):
            dv = 0.0
        v = float(np.clip(v + dv, -89.0, 89.0))

        if clip and k >= 3:
            rr = (target - P * Tval) / np.sqrt(
                np.maximum(target + np.abs(Tval), 0.05))
            sel = valid & m
            if sel.sum() < 30:
                sel = valid
            sg = mad(rr[sel]) if sel.sum() else 1.0
            newm = np.abs(rr) < clip * max(sg, 1e-7)
            if (valid & newm).sum() >= 70:
                m = newm

        if abs(dv) < 1e-5 and k > 5:
            break

    # Final continuum refit at the converged shift, then a robust quality score.
    pos = x - v
    valid = (pos >= 2.0) & (pos <= n - 3.0)
    pc = np.clip(pos, 0.0, n - 1.0)
    Tval = f(pc)
    ok = valid & m
    if ok.sum() < 60:
        ok = valid
    base_w = 1.0 / np.maximum(target + np.abs(Tval), 0.05)
    w = np.sqrt(np.maximum(base_w * ok, 0.0))
    try:
        c = np.linalg.lstsq((X * Tval[:, None]) * w[:, None],
                            target * w, rcond=None)[0]
        P = X @ c
    except Exception:
        P = np.ones(n)

    resid = target - P * Tval
    z = (resid * np.sqrt(np.maximum(base_w * valid, 0.0)))
    sel = valid & m
    if sel.sum() < 40:
        sel = valid
    if sel.sum() < 20:
        quality = 1e6
    else:
        zz = np.abs(z[sel])
        # Bounded mean keeps genuine mismatches influential without one spike dominating.
        quality = float(np.mean(np.minimum(zz, 6.0) ** 2))
    return v, quality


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

    Ac = cover(np.maximum(A, 0.008), T)
    Bc = cover(np.maximum(B, 0.008), T)

    v0 = ccf_start(Ac, Bc)
    vf, qf = solve_dir(Ac, Bc, v0)

    # Forward-backward symmetric fit: reverse uses B as template for A.
    vr_raw, qr = solve_dir(Bc, Ac, -vf)
    vr = -vr_raw

    if not np.isfinite(vf):
        return 0.0
    if not np.isfinite(vr):
        return float(np.clip(vf, -90.0, 90.0) * STEP)

    diff = abs(vf - vr)
    if diff <= 0.45:
        v = 0.5 * (vf + vr)
    elif diff <= 1.2:
        # Mild quality weighting when the two directions are still compatible.
        eps = 1e-9
        wf = 1.0 / (qf + eps)
        wr = 1.0 / (qr + eps)
        if not (np.isfinite(wf) and np.isfinite(wr)) or (wf + wr) <= 0:
            v = 0.5 * (vf + vr)
        else:
            v = (wf * vf + wr * vr) / (wf + wr)
            # Never let quality weighting drift more than a third of a pixel
            # from the plain symmetric average.
            vmid = 0.5 * (vf + vr)
            v = float(np.clip(v, vmid - 0.35, vmid + 0.35))
    else:
        # Strong disagreement: trust the direction with clearly better fit;
        # otherwise retain the proven forward solution.
        if qr < 0.70 * qf:
            v = vr
        elif qf < 0.70 * qr:
            v = vf
        else:
            v = vf

    if not np.isfinite(v):
        v = vf
    return float(np.clip(v, -90.0, 90.0) * STEP)
