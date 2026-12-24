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
    w = int(w) | 1
    c = percentile_filter(S, 95, w, mode="nearest")
    c = gaussian_filter1d(c, w / 3.0, mode="nearest")
    return S / np.maximum(c, 1e-9)


def cover(S, T):
    bad = T < 0.995
    good = np.convolve(bad.astype(float), np.ones(5, dtype=float), "same") == 0.0
    if good.mean() > 0.35 and good.sum() > 20:
        idx = np.flatnonzero(good)
        return np.interp(np.arange(len(S), dtype=float), idx.astype(float), S[idx])
    return S.copy()


def small_lstsq(M, y):
    H = M.T @ M
    rhs = M.T @ y
    d = np.diag(H)
    lam = 1e-11 * (np.max(d) + 1.0)
    H[np.diag_indices_from(H)] += lam
    try:
        return np.linalg.solve(H, rhs)
    except Exception:
        return np.linalg.lstsq(M, y, rcond=None)[0]


def huber_score(rr):
    rr = np.asarray(rr, float)
    if rr.size == 0:
        return 1e9
    z = np.minimum(np.abs(rr), 20.0)
    delta = 3.5
    rho = np.where(z <= delta, 0.5 * z * z, delta * (z - 0.5 * delta))
    return float(np.mean(rho))


def ccf_start(sa, sb):
    n = len(sa)
    a = sa - sa.mean()
    b = sb - sb.mean()
    N = 2 * n
    c = np.fft.irfft(np.conj(np.fft.rfft(a, N)) * np.fft.rfft(b, N), N)
    L = np.arange(-90, 91)
    q = c[L] / (1.0 - np.abs(L) / float(n))
    q = np.nan_to_num(q, nan=-2.0, posinf=-2.0, neginf=-2.0)
    return float(L[int(np.argmax(q))])


def solve_global(A, B, v, clip=CLIP, it=12):
    n = len(A)
    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, A)
        g = f.derivative()
    except Exception:
        return float(np.clip(v, -89.0, 89.0))

    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, 3)
    m = np.ones(n, bool)
    v = float(np.clip(v, -89.0, 89.0))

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
            c = np.linalg.lstsq((X * T[:, None]) * sw[:, None],
                                B * sw, rcond=None)[0]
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
    return float(np.clip(v, -90.0, 90.0))


def chunk_peak(sa, sb, T, l, r):
    n = len(sa)
    Ls = np.arange(-90, 91)
    xs = np.arange(l, r)
    idx = xs[None, :] - Ls[:, None]
    valid = (idx >= 0) & (idx <= n - 1)
    idxc = np.clip(idx, 0, n - 1)
    av = sa[idxc]
    bv = np.broadcast_to(sb[l:r][None, :], av.shape)
    tv = T[idxc]
    tb = T[l:r][None, :]
    w = (valid & (tv > 0.15) & (tb > 0.15)).astype(float)
    sw = w.sum(1)
    good = sw > 20.0
    ma = (w * av).sum(1) / np.maximum(sw, 1.0)
    mb = (w * bv).sum(1) / np.maximum(sw, 1.0)
    da = av - ma[:, None]
    db = bv - mb[:, None]
    va = (w * da * da).sum(1)
    vb = (w * db * db).sum(1)
    cv = (w * da * db).sum(1)
    den = np.sqrt(np.maximum(va, 0.0) * np.maximum(vb, 0.0))
    c = np.where(good & (den > 1e-12), cv / np.maximum(den, 1e-30), -2.0)
    i = int(np.argmax(c))
    v = float(Ls[i])
    if 0 < i < len(c) - 1:
        d = c[i - 1] - 2.0 * c[i] + c[i + 1]
        if d < -1e-14:
            sh = 0.5 * (c[i - 1] - c[i + 1]) / d
            v += float(np.clip(sh, -0.6, 0.6))
    return float(np.clip(v, -89.0, 89.0))


def seg_fit_and_score(f, g, B, x, l, r, v, deg=2):
    n = len(B)
    xs = np.arange(l, r, dtype=float)
    yb = B[l:r]
    t = 2.0 * (xs - 0.5 * (l + r - 1.0)) / max(float(r - l), 1.0)
    X = np.polynomial.chebyshev.chebvander(t, deg)
    pos = xs - v
    valid = (pos >= 1.5) & (pos <= n - 2.5)
    if valid.sum() < 40:
        return v, 1e3, 1e3
    pc = np.clip(pos, 0.0, n - 1.0)
    A = f(pc)
    var = np.maximum(yb + np.abs(A), 0.05)
    sw = np.sqrt(np.where(valid, 1.0 / var, 0.0))
    M = (X * A[:, None]) * sw[:, None]
    try:
        c = small_lstsq(M, yb * sw)
        P = X @ c
    except Exception:
        return v, 1e3, 1e3
    rr = (yb - P * A) / np.sqrt(var)
    return float(v), huber_score(rr[valid]), mad(rr[valid])


def solve_segment(f, g, B, l, r, v0):
    n = len(B)
    xs = np.arange(l, r, dtype=float)
    yb = B[l:r]
    t = 2.0 * (xs - 0.5 * (l + r - 1.0)) / max(float(r - l), 1.0)
    X = np.polynomial.chebyshev.chebvander(t, 2)
    m = np.ones(len(xs), bool)
    v = float(np.clip(v0, -89.0, 89.0))

    for k in range(10):
        pos = xs - v
        valid = (pos >= 1.5) & (pos <= n - 2.5)
        ok = valid & m
        if ok.sum() < 0.35 * valid.sum() or ok.sum() < 40:
            m = np.ones(len(xs), bool)
            ok = valid
        if ok.sum() < 30:
            break
        pc = np.clip(pos, 0.0, n - 1.0)
        A = f(pc)
        D = -g(pc)
        var = np.maximum(yb + np.abs(A), 0.05)
        sw = np.sqrt(np.maximum(ok / var, 0.0))

        M = (X * A[:, None]) * sw[:, None]
        try:
            c = small_lstsq(M, yb * sw)
            P = X @ c
        except Exception:
            break

        J = np.c_[(X * A[:, None]) * sw[:, None], P * D * sw]
        yv = (yb - P * A) * sw
        try:
            H = J.T @ J
            rhs = J.T @ yv
            dg = np.diag(H)
            H[np.diag_indices_from(H)] += 1e-11 * (np.max(dg) + 1.0)
            sol = np.linalg.solve(H, rhs)
            dv = float(np.clip(sol[-1], -2.0, 2.0))
        except Exception:
            dv = 0.0
        if not np.isfinite(dv):
            dv = 0.0
        v = float(np.clip(v + dv, -89.0, 89.0))

        if k >= 2:
            rr = (yb - P * A) / np.sqrt(var)
            sel = valid & m
            if sel.sum() < 30:
                sel = valid
            sg = mad(rr[sel]) if sel.sum() else 1.0
            newm = np.abs(rr) < CLIP * max(sg, 1e-7)
            if (valid & newm).sum() >= 0.45 * valid.sum():
                m = newm
        if abs(dv) < 1e-4 and k > 4:
            break

    # Final linear fit and uncertainty estimate.
    pos = xs - v
    valid = (pos >= 1.5) & (pos <= n - 2.5)
    ok = valid & m
    if ok.sum() < 40:
        ok = valid
    if ok.sum() < 30:
        return v, 1e3, 1e3
    pc = np.clip(pos, 0.0, n - 1.0)
    A = f(pc)
    D = -g(pc)
    var = np.maximum(yb + np.abs(A), 0.05)
    sw = np.sqrt(np.maximum(ok / var, 0.0))
    try:
        c = small_lstsq((X * A[:, None]) * sw[:, None], yb * sw)
        P = X @ c
    except Exception:
        return v, 1e3, 1e3
    J = np.c_[(X * A[:, None]) * sw[:, None], P * D * sw]
    rr_all = (yb - P * A) / np.sqrt(var)
    rr = rr_all[ok]
    sc = max(mad(rr), 1e-6)
    score = huber_score(rr_all[valid])
    H = J.T @ J
    dg = np.diag(H)
    H[np.diag_indices_from(H)] += 1e-10 * (np.max(dg) + 1.0)
    try:
        covdiag = abs(np.linalg.inv(H)[-1, -1])
        sigv = max(sc, 0.25) * np.sqrt(max(covdiag, 0.0))
    except Exception:
        sigv = 1.0
    if not np.isfinite(sigv):
        sigv = 1.0
    return float(v), float(score), float(sigv)


def weighted_median(vals, weights):
    vals = np.asarray(vals, float)
    weights = np.maximum(np.asarray(weights, float), 0.0)
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    c = np.cumsum(w)
    if c.size == 0 or c[-1] <= 0:
        return float(np.median(vals))
    i = int(np.searchsorted(c, 0.5 * c[-1]))
    return float(v[min(i, len(v) - 1)])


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

    sa = 1.0 - flat(Ac)
    sb = 1.0 - flat(Bc)
    v0 = ccf_start(sa, sb)
    vg = solve_global(Ac, Bc, v0)
    if not np.isfinite(vg):
        vg = v0

    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, Ac)
        g = f.derivative()
    except Exception:
        return float(np.clip(vg, -90.0, 90.0) * STEP)

    # Clipped flattened spectra for the local starts.
    sc = max(mad(sa[(T > 0.15)]) if (T > 0.15).sum() > 50 else mad(sa), 1e-5)
    sac = np.clip(sa, -4.0 * sc, 8.0 * sc)
    sbc = np.clip(sb, -4.0 * sc, 8.0 * sc)

    starts = [0, 170, 340, 510, 674]
    ends = [350, 520, 690, 860, 1024]

    vals, scores, sigs = [], [], []
    for l, r in zip(starts, ends):
        vp = chunk_peak(sac, sbc, T, l, r)
        v1, s1, g1 = solve_segment(f, g, Bc, l, r, vp)
        best = (v1, s1, g1)
        if abs(vp - vg) > 0.20:
            v2, s2, g2 = solve_segment(f, g, Bc, l, r, vg)
            if s2 < best[1]:
                best = (v2, s2, g2)
        vals.append(best[0])
        scores.append(best[1])
        sigs.append(best[2])

    vals = np.asarray(vals, float)
    sigs = np.maximum(np.asarray(sigs, float), 0.03)
    rw = 1.0 / (sigs * sigs + 0.06 * 0.06)
    vm = weighted_median(vals, rw)
    inl = np.abs(vals - vm) < 0.32
    if inl.sum() >= 3 and rw[inl].sum() > 0.55 * rw.sum():
        wi = 1.0 / (sigs[inl] ** 2 + 0.015 ** 2)
        vc = float(np.sum(vals[inl] * wi) / np.sum(wi))
        spread = float(np.sqrt(np.sum(wi * (vals[inl] - vc) ** 2) / np.sum(wi)))
        if (abs(vc - vg) > 0.12 and spread < 0.22
                and np.isfinite(vc)):
            sg_chunks, sm_chunks = [], []
            for l, r in zip(starts, ends):
                _, sg0, _ = seg_fit_and_score(f, g, Bc, x, l, r, vg)
                _, sm0, _ = seg_fit_and_score(f, g, Bc, x, l, r, vc)
                sg_chunks.append(sg0)
                sm_chunks.append(sm0)
            mg = float(np.median(sg_chunks))
            mm = float(np.median(sm_chunks))
            if mm < mg - 0.003 and mm < 0.99 * mg:
                vg = vc

    return float(np.clip(vg, -90.0, 90.0) * STEP)
