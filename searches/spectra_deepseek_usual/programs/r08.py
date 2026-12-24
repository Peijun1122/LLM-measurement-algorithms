import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

STEP = 800.0


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def tukey(z, c=4.2):
    u = np.abs(z) / c
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def wls(M, y, w):
    w = np.maximum(np.asarray(w, float), 0.0)
    sw = np.sqrt(w)
    Mw = M * sw[:, None]
    yw = y * sw
    H = Mw.T @ Mw
    b = Mw.T @ yw
    dg = np.diag(H)
    H[np.diag_indices_from(H)] += 1e-9 * (np.max(dg) + 1e-12)
    try:
        return np.linalg.solve(H, b)
    except Exception:
        return np.linalg.lstsq(Mw, yw, rcond=None)[0]


def telluric_scale(y, t, T):
    m = (T > 0.965).astype(float)
    den = gaussian_filter1d(m, 25.0, mode="nearest")
    num = gaussian_filter1d(y * m, 25.0, mode="nearest")
    base = num / np.maximum(den, 1e-4)
    deep = (T < 0.88) & (T > 0.03)
    if deep.sum() < 8:
        return 1.0
    r = y - base
    q = r[deep] / np.minimum(t[deep], -0.05)
    q = q[np.isfinite(q) & (q > -0.5) & (q < 3.5)]
    if q.size < 6:
        return 1.0
    return float(np.clip(np.median(q), 0.5, 1.6))


def highpass(u, Tc, sigma=18.0):
    m = (Tc > 0.16).astype(float)
    if m.sum() < 120:
        m = np.ones_like(Tc)
    den = np.maximum(gaussian_filter1d(m, sigma, mode="nearest"), 1e-4)
    base = gaussian_filter1d(u * m, sigma, mode="nearest") / den
    return (u - base) * m


def weighted_corr(a, b, w):
    sw = float(w.sum())
    if sw < 1e-8:
        return -2.0
    ma = float((w * a).sum() / sw)
    mb = float((w * b).sum() / sw)
    da = a - ma
    db = b - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-14 or vb < 1e-14:
        return -2.0
    return float((w * da * db).sum() / np.sqrt(va * vb))


def scan_corr(a, b, w):
    n = len(a)
    Ls = np.arange(-88, 89)
    out = np.full(len(Ls), -2.0)
    for j, L0 in enumerate(Ls):
        L = int(L0)
        if L >= 0:
            aa = a[0:n - L]
            bb = b[L:n]
            ww = w[0:n - L] * w[L:n]
        else:
            k = -L
            aa = a[k:n]
            bb = b[0:n - k]
            ww = w[k:n] * w[0:n - k]
        out[j] = weighted_corr(aa, bb, ww)
    return Ls, out


def peaks(Ls, c, k=3, sep=2.5):
    c = np.nan_to_num(c, nan=-2.0)
    loc = [i for i in range(1, len(c) - 1)
           if c[i] >= c[i - 1] and c[i] > c[i + 1]]
    if not loc:
        loc = [int(np.argmax(c))]
    loc = sorted(set(loc), key=lambda i: -c[i])
    out = []
    for i in loc:
        den = c[i - 1] - 2.0 * c[i] + c[i + 1]
        sh = 0.5 * (c[i - 1] - c[i + 1]) / den if den < -1e-14 else 0.0
        sh = float(np.clip(sh, -0.6, 0.6))
        v = float(Ls[i]) + sh
        if all(abs(v - q) >= sep for q in out):
            out.append(v)
        if len(out) >= k:
            break
    return out


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n < 64:
        return 0.0

    x = np.arange(n, dtype=float)
    Tc = np.clip(np.nan_to_num(T, nan=1.0), 0.02, 1.0)
    t = np.log(Tc)
    Araw = np.maximum(np.nan_to_num(A, nan=0.01), 0.008)
    Braw = np.maximum(np.nan_to_num(B, nan=0.01), 0.008)

    yA = np.clip(np.log(Araw), -6.0, 3.0)
    yB = np.clip(np.log(Braw), -6.0, 3.0)

    aA = telluric_scale(yA, t, Tc)
    aB = telluric_scale(yB, t, Tc)
    uA = np.clip(yA - aA * t, -6.0, 3.0)
    uB = np.clip(yB - aB * t, -6.0, 3.0)

    rel = 0.20 + 0.80 * Tc
    hA = highpass(uA, Tc)
    hB = highpass(uB, Tc)

    scA = max(mad(hA[Tc > 0.16]), 1e-4)
    scB = max(mad(hB[Tc > 0.16]), 1e-4)
    hA = np.clip(hA, -4.5 * scA, 4.5 * scA)
    hB = np.clip(hB, -4.5 * scB, 4.5 * scB)

    wsearch = rel * (Tc > 0.12)
    Ls, prof = scan_corr(hA, hB, wsearch)

    med = float(np.median(prof))
    scp = mad(prof)
    zpeak = (float(np.max(prof)) - med) / max(scp, 1e-6)
    if zpeak < 3.2 or float(np.max(prof)) < 0.015:
        return 0.0

    gA = np.gradient(hA) * (Tc > 0.16)
    gB = np.gradient(hB) * (Tc > 0.16)
    sg = max(mad(np.r_[gA[Tc > 0.16], gB[Tc > 0.16]]), 1e-4)
    gA = np.clip(gA, -4.0 * sg, 4.0 * sg)
    gB = np.clip(gB, -4.0 * sg, 4.0 * sg)
    _, gprof = scan_corr(gA, gB, wsearch)

    cand = peaks(Ls, prof, k=3, sep=2.5)
    cand.extend(peaks(Ls, gprof, k=1, sep=2.5))

    uniq = []
    for v in cand:
        if np.isfinite(v) and -89.0 <= v <= 89.0:
            if all(abs(v - q) >= 1.8 for q in uniq):
                uniq.append(float(v))
    if not uniq:
        return 0.0
    candidates = uniq[:4]

    X = np.polynomial.chebyshev.chebvander(2.0 * x / max(n - 1.0, 1.0) - 1.0, 3)

    def fit(template, target, rawT, rawY, relT, relY, v0):
        spl = CubicSpline(x, template)
        dspl = spl.derivative()
        v = float(v0)
        rob = np.ones(n, float)
        last = None

        for it in range(6):
            pos = x - v
            valid = (pos >= 2.0) & (pos <= n - 3.0)
            pc = np.clip(pos, 0.0, n - 1.0)
            tsrc = np.interp(pos, x, relT)
            Tval = spl(pc)
            D = -dspl(pc)
            d = target - Tval
            Asrc = np.interp(pos, x, rawT)
            wph = (Asrc * rawY) / (Asrc + rawY + 1e-4)
            wph = np.maximum(wph, 1e-6)
            wb = wph * valid * tsrc * relY
            w = wb * rob
            if w.sum() < 1e-8:
                break

            M = np.column_stack((X, D))
            sol = wls(M, d, w)
            if not np.isfinite(sol).all():
                break
            dv = float(np.clip(sol[-1], -1.5, 1.5))
            resid = d - (X @ sol[:-1] + D * dv)
            z = resid * np.sqrt(np.maximum(wb, 0.0))
            sel = valid & (tsrc > 0.48) & (relY > 0.48)
            if sel.sum() < 80:
                sel = valid
            scl = mad(z[sel]) if sel.sum() else 1e-4
            rob = tukey(z / max(scl, 1e-6), 4.2)
            v += dv
            if abs(dv) < 2e-5 and it >= 2:
                break

        for _ in range(2):
            pos = x - v
            valid = (pos >= 2.0) & (pos <= n - 3.0)
            pc = np.clip(pos, 0.0, n - 1.0)
            tsrc = np.interp(pos, x, relT)
            Tval = spl(pc)
            d = target - Tval
            Asrc = np.interp(pos, x, rawT)
            wph = np.maximum((Asrc * rawY) / (Asrc + rawY + 1e-4), 1e-6)
            wb = wph * valid * tsrc * relY
            w = wb * rob
            if w.sum() < 1e-8:
                break
            sol = wls(X, d, w)
            if not np.isfinite(sol).all():
                break
            resid = d - X @ sol
            z = resid * np.sqrt(np.maximum(wb, 0.0))
            sel = valid & (tsrc > 0.48) & (relY > 0.48)
            if sel.sum() < 80:
                sel = valid
            scl = mad(z[sel]) if sel.sum() else 1e-4
            rob = tukey(z / max(scl, 1e-6), 4.0)

        pos = x - v
        valid = (pos >= 2.0) & (pos <= n - 3.0)
        tsrc = np.interp(pos, x, relT)
        pc = np.clip(pos, 0.0, n - 1.0)
        Tval = spl(pc)
        d = target - Tval
        Asrc = np.interp(pos, x, rawT)
        wph = np.maximum((Asrc * rawY) / (Asrc + rawY + 1e-4), 1e-6)
        wb = wph * valid * tsrc * relY
        sol = wls(X, d, wb * rob)
        resid = d - X @ sol
        z = resid * np.sqrt(np.maximum(wb, 0.0))
        sel = valid & (tsrc > 0.48) & (relY > 0.48) & (Asrc > 0.03)
        if sel.sum() < 100:
            sel = valid
        scl = mad(z[sel]) if sel.sum() else 1e-4
        return {
            "v": float(v),
            "resid": resid,
            "wb": wb,
            "sel": sel,
            "scale": float(max(scl, 1e-7)),
        }

    fits = [fit(uA, uB, Araw, Braw, rel, rel, v0) for v0 in candidates]
    fits = [f for f in fits if f["sel"].sum() >= 80]
    if not fits:
        return 0.0

    common = max(min(f["scale"] for f in fits), 1e-7)
    best = fits[0]
    best_score = np.inf
    kap = 2.5

    for f in fits:
        sel = f["sel"]
        zz = np.abs(f["resid"][sel]) * np.sqrt(np.maximum(f["wb"][sel], 0.0)) / common
        zz = np.minimum(zz, 12.0)
        rho = np.where(zz <= kap, 0.5 * zz * zz, kap * (zz - 0.5 * kap))
        score = float(rho.mean()) + 0.03 * (1.0 - float(sel.mean()))
        if score < best_score:
            best_score = score
            best = f

    vbest = best["v"]

    rev = fit(uB, uA, Braw, Araw, rel, rel, -vbest)
    vback = -rev["v"]
    if np.isfinite(vback) and abs(vback - vbest) < 0.8 and rev["scale"] < 2.5 * best["scale"]:
        vbest = 0.5 * (vbest + vback)

    return float(vbest * STEP)
