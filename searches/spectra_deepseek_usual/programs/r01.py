import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline

STEP = 800.0


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1.0
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def tukey(z, c=4.5):
    u = np.abs(z) / c
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def corrected_log(S, T):
    tc = np.clip(T, 0.04, 1.0)
    y = np.log(np.maximum(S, 0.015)) - np.log(tc)
    return np.clip(y, -6.0, 2.5)


def wls(D, y, w):
    sw = np.sqrt(np.maximum(w, 0.0))
    M = D * sw[:, None]
    z = y * sw
    H = M.T @ M
    r = M.T @ z
    d = np.diag(H).copy()
    H[np.diag_indices_from(H)] += 1e-10 * np.maximum(d, 1e-12)
    try:
        return np.linalg.solve(H, r)
    except Exception:
        return np.linalg.lstsq(M, z, rcond=None)[0]


def line_signal(logS, T, sigma=40.0):
    m = (T > 0.20).astype(float)
    if m.sum() < 20:
        m = np.ones_like(T)
    den = gaussian_filter1d(m, sigma, mode="nearest")
    num = gaussian_filter1d(logS * m, sigma, mode="nearest")
    cont = num / np.maximum(den, 1e-5)
    y = (logS - cont) * m
    vv = y[m > 0]
    med = np.median(vv) if vv.size else 0.0
    sc = mad(vv)
    y = np.clip(y - med, -4.5 * sc, 4.5 * sc) * m
    return y, m


def ccf_curve(p, q):
    n = len(p)
    N = 2 * n
    cc = np.fft.irfft(
        np.conj(np.fft.rfft(p, N)) * np.fft.rfft(q, N), N
    )
    pp = np.r_[0.0, np.cumsum(p * p)]
    qq = np.r_[0.0, np.cumsum(q * q)]
    Ls = np.arange(-90, 91)
    out = np.empty(len(Ls), float)
    for k, L in enumerate(Ls):
        ia = max(0, -L)
        ja = min(n, n - L)
        ib = ia + L
        jb = ja + L
        ea = pp[ja] - pp[ia]
        eb = qq[jb] - qq[ib]
        den = np.sqrt(max(ea, 0.0) * max(eb, 0.0))
        cval = cc[L] if L >= 0 else cc[N + L]
        out[k] = cval / den if den > 1e-12 else 0.0
    return Ls, out


def top_peaks(Ls, c, k, sep=4):
    loc = []
    for i in range(1, len(c) - 1):
        if c[i] >= c[i - 1] and c[i] > c[i + 1]:
            loc.append(i)
    if len(loc) < k:
        extra = list(np.argsort(c)[::-1])
        loc = loc + extra
    order = sorted(set(loc), key=lambda i: -c[i])
    out = []
    for i in order:
        l = int(Ls[i])
        if all(abs(l - o) >= sep for o in out):
            out.append(l)
        if len(out) >= k:
            break
    return out


def refine(v0, ac, bc, Braw, T, X, x):
    n = len(x)
    spl = CubicSpline(x, ac)
    dspl = spl.derivative()
    v = float(v0)
    rob = np.ones(n, float)
    last_base = None
    last_valid = None

    for it in range(10):
        pos = x - v
        pp = np.clip(pos, 0.0, n - 1.0)
        idx = np.clip(np.rint(pos).astype(int), 0, n - 1)
        tsrc = T[idx]
        valid = (pos >= 1.0) & (pos <= n - 2.0) & (T > 0.04) & (tsrc > 0.04)
        if valid.sum() < 120:
            valid = (pos >= 1.0) & (pos <= n - 2.0)
        rel = np.clip(np.minimum(T, tsrc), 0.04, 1.0)
        base = np.maximum(Braw, 0.02) * rel

        as_ = spl(pp)
        gcol = -dspl(pp)
        d = bc - as_
        w = base * valid * rob
        if not np.isfinite(w).all() or w.sum() < 1e-8:
            break

        sol = wls(np.column_stack((X, gcol)), d, w)
        dv_raw = float(sol[-1])
        if not np.isfinite(dv_raw):
            break
        dv = float(np.clip(dv_raw, -1.5, 1.5))
        resid = d - X @ sol[:-1] - gcol * dv_raw

        zraw = resid * np.sqrt(base * valid)
        vv = zraw[valid]
        sc = mad(vv)
        rob = tukey(zraw / max(sc, 1e-5), 4.5)
        v += dv
        last_base = base
        last_valid = valid
        if abs(dv) < 2e-5 and it > 2:
            break

    # final polynomial IRLS at the converged velocity
    pos = x - v
    pp = np.clip(pos, 0.0, n - 1.0)
    idx = np.clip(np.rint(pos).astype(int), 0, n - 1)
    tsrc = T[idx]
    valid = (pos >= 1.0) & (pos <= n - 2.0) & (T > 0.04) & (tsrc > 0.04)
    if valid.sum() < 120:
        valid = (pos >= 1.0) & (pos <= n - 2.0)
    rel = np.clip(np.minimum(T, tsrc), 0.04, 1.0)
    base = np.maximum(Braw, 0.02) * rel
    d = bc - spl(pp)

    for _ in range(3):
        w = base * valid * rob
        if w.sum() < 1e-8:
            break
        c = wls(X, d, w)
        resid = d - X @ c
        zraw = resid * np.sqrt(base * valid)
        sc = mad(zraw[valid])
        rob = tukey(zraw / max(sc, 1e-5), 4.0)

    return v, resid, valid, rel


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    x = np.arange(n, dtype=float)

    araw = corrected_log(A, T)
    braw = corrected_log(B, T)

    good = T > 0.10
    if good.sum() > 50:
        ac = np.interp(x, x[good], araw[good])
    else:
        ac = araw.copy()
    ac = np.clip(ac, -5.0, 2.2)
    bc = np.clip(braw, -5.0, 2.2)

    sa, _ = line_signal(ac, T)
    sb, _ = line_signal(bc, T)

    Ls, c1 = ccf_curve(sa, sb)
    da = np.gradient(sa) * (T > 0.20)
    db = np.gradient(sb) * (T > 0.20)
    da = np.clip(da, -4.5 * mad(da[T > 0.20]), 4.5 * mad(da[T > 0.20]))
    db = np.clip(db, -4.5 * mad(db[T > 0.20]), 4.5 * mad(db[T > 0.20]))
    _, c2 = ccf_curve(da, db)

    cand = []
    for p in top_peaks(Ls, c1, 3):
        if all(abs(p - q) >= 3 for q in cand):
            cand.append(p)
    for p in top_peaks(Ls, c2, 2):
        if all(abs(p - q) >= 3 for q in cand):
            cand.append(p)
    if not cand:
        return 0.0

    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, 3)
    results = []
    for v0 in cand:
        v, resid, valid, rel = refine(v0, ac, bc, B, T, X, x)
        zz = resid * np.sqrt(np.maximum(B, 0.02))
        sel = valid & (rel > 0.15)
        if sel.sum() < 40:
            sel = valid
        sig = mad(zz[sel]) if sel.sum() else 1.0
        results.append((v, resid, valid, rel, sig))

    common = max(min(r[4] for r in results), 1e-4)
    best_v = results[0][0]
    best_score = np.inf
    sqrtB = np.sqrt(np.maximum(B, 0.02))

    for v, resid, valid, rel, _ in results:
        rw = rel * valid
        denom = rw.sum()
        if denom < 1e-9:
            continue
        z = resid * sqrtB / common
        e = np.minimum(z * z, 9.0)
        score = float((rw * e).sum() / denom)
        if score < best_score:
            best_score = score
            best_v = v

    return float(best_v * STEP)
