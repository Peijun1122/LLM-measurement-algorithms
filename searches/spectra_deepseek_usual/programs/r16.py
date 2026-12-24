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
    c = gaussian_filter1d(
        percentile_filter(S, 95, w, mode="nearest"),
        w / 3.0, mode="nearest"
    )
    return S / np.maximum(c, 1e-9)


def ccf_start_flat(fa, fb):
    n = len(fa)
    a = 1.0 - fa
    b = 1.0 - fb
    a = a - a.mean()
    b = b - b.mean()
    N = 2 * n
    c = np.fft.irfft(
        np.conj(np.fft.rfft(a, N)) * np.fft.rfft(b, N), N
    )
    L = np.arange(-90, 91)
    q = c[L] / (1.0 - np.abs(L) / float(n))
    q = np.nan_to_num(q, nan=-2.0, posinf=-2.0, neginf=-2.0)
    return float(L[int(np.argmax(q))])


def solve(template, target, v0, rel, deg=3, clip=CLIP, it=12):
    n = len(template)
    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, template)
        g = f.derivative()
    except Exception:
        return 0.0

    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, deg)
    m = np.ones(n, bool)
    v = float(np.clip(v0, -89.0, 89.0))

    for k in range(it):
        pos = x - v
        valid = (pos >= 2.0) & (pos <= n - 3.0)
        ok = valid & m
        if (valid & m & (rel > 0.02)).sum() < 60:
            m = np.ones(n, bool)
            ok = valid
        if (valid & ok & (rel > 0.02)).sum() < 35:
            break

        pc = np.clip(pos, 0.0, n - 1.0)
        Tval = f(pc)
        D = -g(pc)
        rsrc = np.interp(pc, x, rel)
        rp = np.clip(rel * rsrc, 0.0, 1.0)

        denom = np.maximum(target + np.abs(Tval), 0.05)
        wbase = rp / denom
        sw = np.sqrt(np.maximum(wbase * ok, 0.0))

        M = (X * Tval[:, None]) * sw[:, None]
        try:
            c = np.linalg.lstsq(M, target * sw, rcond=None)[0]
        except Exception:
            break
        P = X @ c

        J = np.c_[X * Tval[:, None], P * D] * sw[:, None]
        r = (target - P * Tval) * sw
        try:
            sol = np.linalg.lstsq(J, r, rcond=None)[0]
            dv = float(np.clip(sol[-1], -2.0, 2.0))
        except Exception:
            dv = 0.0
        if not np.isfinite(dv):
            dv = 0.0
        v = float(np.clip(v + dv, -89.0, 89.0))

        if clip and k >= 3:
            rr = (target - P * Tval) * np.sqrt(np.maximum(wbase, 0.0))
            sel = valid & m & (rp > 0.08)
            if sel.sum() < 30:
                sel = valid & (rp > 0.02)
            if sel.sum() < 20:
                sel = valid
            sg = mad(rr[sel]) if sel.sum() else 1.0
            newm = np.abs(rr) < clip * max(sg, 1e-7)
            if (valid & newm & (rp > 0.02)).sum() >= 60:
                m = newm

        if abs(dv) < 1e-5 and k > 5:
            break

    return float(np.clip(v, -90.0, 90.0))


def align_corr(fa, fb, rel, v):
    n = len(fa)
    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, fa)
    except Exception:
        return -2.0
    pos = x - v
    valid = (pos >= 2.0) & (pos <= n - 3.0)
    pc = np.clip(pos, 0.0, n - 1.0)
    a = f(pc)
    rsrc = np.interp(pc, x, rel)
    w = valid * np.clip(rel * rsrc, 0.0, 1.0)
    sel = w > 0.015
    if sel.sum() < 50:
        sel = valid
        w = sel.astype(float)
    if sel.sum() < 30:
        return -2.0
    ww = w[sel]
    sw = float(ww.sum())
    if sw < 1e-12:
        return -2.0
    aa = a[sel]
    bb = fb[sel]
    ma = float((ww * aa).sum() / sw)
    mb = float((ww * bb).sum() / sw)
    da = aa - ma
    db = bb - mb
    va = float((ww * da * da).sum())
    vb = float((ww * db * db).sum())
    if va < 1e-14 or vb < 1e-14:
        return -2.0
    return float((ww * da * db).sum() / np.sqrt(va * vb))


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

    bad = (T < 0.995).astype(float)
    clean = np.convolve(bad, np.ones(5, dtype=float), "same") == 0.0
    use_bridge = (clean.mean() > 0.35) and (clean.sum() > 20)

    Tclip = np.clip(T, 0.05, 1.0)

    if use_bridge:
        idx = np.flatnonzero(clean)
        x = np.arange(n, dtype=float)
        Ac = np.interp(x, idx.astype(float), Araw[idx])
        Bc = np.interp(x, idx.astype(float), Braw[idx])
    else:
        # In very dense telluric stretches bridging destroys the stretch.
        # Divide by the known transmission and let its value downweight noise.
        Tc = np.clip(T, 0.08, 1.0)
        Ac = np.clip(Araw / Tc, 0.005, 4.0)
        Bc = np.clip(Braw / Tc, 0.005, 4.0)
        Tclip = Tc

    rel = np.clip(Tclip, 0.05, 1.0)

    Af = flat(Ac)
    Bf = flat(Bc)
    v0 = ccf_start_flat(Af, Bf)

    v_raw = solve(Ac, Bc, v0, rel, deg=3)

    candidates = [("raw", v_raw)]

    # Locally continuum-normalised fit for join/continuum-step robustness.
    v_flat = solve(Af, Bf, v0, rel, deg=2)
    candidates.append(("flat", v_flat))

    # A more flexible smooth continuum reduces bias in dense molecular bands.
    v_d5 = solve(Ac, Bc, v0, rel, deg=5)
    candidates.append(("d5", v_d5))

    craw = align_corr(Af, Bf, rel, v_raw)
    best_name, best_v, best_c = "raw", v_raw, craw

    for name, vv in candidates[1:]:
        if not np.isfinite(vv):
            continue
        cc = align_corr(Af, Bf, rel, vv)
        if cc > best_c:
            best_c = cc
            best_v = vv
            best_name = name

    v = v_raw
    if best_name != "raw" and np.isfinite(best_c) and np.isfinite(craw):
        if best_c > craw + 6e-4 and abs(best_v - v_raw) > 0.04:
            v = best_v

    if not np.isfinite(v):
        v = v0
    return float(np.clip(v, -90.0, 90.0) * STEP)
