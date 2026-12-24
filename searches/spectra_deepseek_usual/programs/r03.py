import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline

STEP = 800.0


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def tukey(z, c=4.5):
    u = np.abs(z) / c
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def wls(M, y, w):
    w = np.maximum(np.asarray(w, float), 0.0)
    sw = np.sqrt(w)
    Mw = M * sw[:, None]
    yw = y * sw
    H = Mw.T @ Mw
    b = Mw.T @ yw
    d = np.diag(H)
    lam = 1e-9 * (np.max(d) + 1.0)
    H[np.diag_indices_from(H)] += lam
    try:
        return np.linalg.solve(H, b)
    except Exception:
        return np.linalg.lstsq(Mw, yw, rcond=None)[0]


def tell_weight(T):
    # zero in deep tellurics, nearly one in the clean continuum
    return np.clip((T - 0.65) / 0.33, 0.0, 1.0)


def wcorr(a, b, w):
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


def peak_positions(sig, good, maxn=24):
    sm = gaussian_filter1d(sig, 1.0, mode="nearest")
    gv = sm[good]
    if gv.size < 10:
        return np.array([]), np.array([])
    thr = max(3.5 * mad(gv), 0.01)
    idx = []
    for i in range(1, len(sm) - 1):
        if good[i] and sm[i] > sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > thr:
            idx.append(i)
    if not idx:
        return np.array([]), np.array([])
    idx = sorted(idx, key=lambda i: -sm[i])
    pos, dep = [], []
    for i in idx:
        if any(abs(i - int(round(p))) < 2 for p in pos):
            continue
        den = sm[i - 1] - 2.0 * sm[i] + sm[i + 1]
        sh = 0.5 * (sm[i - 1] - sm[i + 1]) / den if den < -1e-12 else 0.0
        sh = float(np.clip(sh, -0.7, 0.7))
        pos.append(i + sh)
        dep.append(max(float(sm[i]), 1e-6))
        if len(pos) >= maxn:
            break
    return np.asarray(pos), np.asarray(dep)


def parabolic_peak(Ls, c, i):
    if i <= 0 or i >= len(c) - 1:
        return float(Ls[i])
    den = c[i - 1] - 2.0 * c[i] + c[i + 1]
    if den >= -1e-14:
        return float(Ls[i])
    sh = 0.5 * (c[i - 1] - c[i + 1]) / den
    return float(Ls[i]) + float(np.clip(sh, -0.6, 0.6))


def correlation_candidates(Ls, c, k=3, sep=3):
    loc = [i for i in range(1, len(c) - 1)
           if c[i] >= c[i - 1] and c[i] > c[i + 1]]
    if not loc:
        loc = [int(np.argmax(c))]
    order = sorted(loc, key=lambda i: -c[i])
    chosen_i = []
    for i in order:
        if all(abs(int(Ls[i]) - int(Ls[j])) >= sep for j in chosen_i):
            chosen_i.append(i)
        if len(chosen_i) >= k:
            break
    out = [(parabolic_peak(Ls, c, i), float(Ls[i]), float(c[i])) for i in chosen_i]
    return out


def fit_candidate(fA, fB, Araw, Braw, T, wT, hT, X, x, v0):
    n = len(x)
    spl = CubicSpline(x, fA)
    dspl = spl.derivative()
    v = float(v0)
    s_prev = 1.0
    rob = np.ones(n, float)
    last_s = 1.0

    for it in range(8):
        pos = x - v
        pc = np.clip(pos, 0.0, n - 1.0)
        edge = (pos >= 1.5) & (pos <= n - 2.5)
        tw_src = np.interp(pos, x, wT)
        tell = wT * tw_src
        valid = edge & (tell > 0.04)
        if valid.sum() < 100:
            valid = edge
            tell = np.maximum(tell, 0.05)

        ash = spl(pc)
        g = -dspl(pc)
        Asrc = np.interp(pos, x, Araw)
        wph = (Asrc * Braw) / (Asrc + Braw + 1e-5)
        w = wph * tell * valid * rob
        if w.sum() < 1e-9:
            break

        M = np.column_stack((ash, X, hT, s_prev * g))
        sol = wls(M, fB, w)
        if not np.isfinite(sol).all():
            break
        mX = X.shape[1]
        s = float(sol[0])
        c = sol[1:1 + mX]
        beta = float(sol[1 + mX])
        dv = float(np.clip(sol[2 + mX], -1.5, 1.5))
        v += dv
        if np.isfinite(s):
            s_prev = float(np.clip(s, 0.2, 3.0))
            last_s = s_prev

        if it >= 2 or abs(dv) < 0.15:
            pos2 = x - v
            pc2 = np.clip(pos2, 0.0, n - 1.0)
            edge2 = (pos2 >= 1.5) & (pos2 <= n - 2.5)
            tw2 = np.interp(pos2, x, wT)
            tell2 = wT * tw2
            valid2 = edge2 & (tell2 > 0.04)
            if valid2.sum() < 100:
                valid2 = edge2
                tell2 = np.maximum(tell2, 0.05)
            ash2 = spl(pc2)
            As2 = np.interp(pos2, x, Araw)
            wph2 = (As2 * Braw) / (As2 + Braw + 1e-5)
            r = fB - (s * ash2 + X @ c + beta * hT)
            z = r * np.sqrt(np.maximum(wph2 * tell2 * valid2, 0.0))
            sel = valid2 & (tell2 > 0.25)
            sc = mad(z[sel]) if sel.sum() > 20 else mad(z[valid2])
            rob = tukey(z / max(sc, 1e-6), 4.5)

        if abs(dv) < 2e-5 and it > 3:
            break

    # final robust linear refit at the converged velocity
    s = last_s
    for _ in range(3):
        pos = x - v
        pc = np.clip(pos, 0.0, n - 1.0)
        edge = (pos >= 1.5) & (pos <= n - 2.5)
        tw_src = np.interp(pos, x, wT)
        tell = wT * tw_src
        valid = edge & (tell > 0.04)
        if valid.sum() < 100:
            valid = edge
            tell = np.maximum(tell, 0.05)
        ash = spl(pc)
        Asrc = np.interp(pos, x, Araw)
        wph = (Asrc * Braw) / (Asrc + Braw + 1e-5)
        w = wph * tell * valid * rob
        if w.sum() < 1e-9:
            break
        M0 = np.column_stack((ash, X, hT))
        sol0 = wls(M0, fB, w)
        if not np.isfinite(sol0).all():
            break
        mX = X.shape[1]
        s = float(sol0[0])
        c = sol0[1:1 + mX]
        beta = float(sol0[1 + mX])
        r = fB - (s * ash + X @ c + beta * hT)
        z = r * np.sqrt(np.maximum(wph * tell * valid, 0.0))
        sel = valid & (tell > 0.25)
        sc = mad(z[sel]) if sel.sum() > 20 else mad(z[valid])
        rob = tukey(z / max(sc, 1e-6), 4.5)

    z = r * np.sqrt(np.maximum(wph * tell * valid, 0.0))
    sel = valid & (tell > 0.25)
    sc = mad(z[sel]) if sel.sum() > 20 else mad(z[valid])
    return {
        "v": float(v), "s": float(s), "r": r, "z": z, "sc": float(max(sc, 1e-7)),
        "valid": valid, "tell": tell, "sigma": float(max(sc, 1e-7))
    }


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    x = np.arange(n, dtype=float)

    Tclip = np.clip(T, 0.05, 1.0)
    wT = tell_weight(Tclip)

    Araw = np.maximum(A, 0.015)
    Braw = np.maximum(B, 0.015)

    yA = np.log(Araw) - np.log(Tclip)
    yB = np.log(Braw) - np.log(Tclip)
    lT = np.log(Tclip)

    good = wT > 0.35
    if good.sum() < 50:
        good = np.ones(n, bool)
    den = np.maximum(gaussian_filter1d(good.astype(float), 35.0, mode="nearest"), 1e-4)
    baseA = gaussian_filter1d(yA * good, 35.0, mode="nearest") / den
    baseB = gaussian_filter1d(yB * good, 35.0, mode="nearest") / den
    baseT = gaussian_filter1d(lT * good, 35.0, mode="nearest") / den

    fA = yA - baseA
    fB = yB - baseB
    hT = lT - baseT

    # soft amplitude clipping for the exhaustive correlation search
    mag = np.abs(fA[good])
    mag = np.concatenate((mag, np.abs(fB[good])))
    q = float(np.quantile(mag, 0.997)) if mag.size else 1.0
    cthr = float(np.clip(max(q, 0.8), 0.8, 2.0))
    fa = np.clip(fA, -cthr, cthr)
    fb = np.clip(fB, -cthr, cthr)

    # exhaustive integer-lag robust correlation
    Ls = np.arange(-90, 91)
    cs = np.full(len(Ls), -2.0, float)
    for j, L in enumerate(Ls):
        L = int(L)
        if L >= 0:
            aa = fa[0:n - L]
            bb = fb[L:n]
            ww = wT[0:n - L] * wT[L:n]
        else:
            aa = fa[-L:n]
            bb = fb[0:n + L]
            ww = wT[-L:n] * wT[0:n + L]
        cs[j] = wcorr(aa, bb, ww)

    corr_c = correlation_candidates(Ls, cs, k=3, sep=3)
    candidates = []
    for vf, Li, _ in corr_c:
        candidates.append(float(vf))

    # translation votes from paired absorption-line centres
    fAr = np.clip(fA, -2.5, 2.5)
    fBr = np.clip(fB, -2.5, 2.5)
    sigA = -fAr
    sigB = -fBr
    gA = wT > 0.30
    gB = wT > 0.30
    pa, da = peak_positions(sigA, gA, maxn=24)
    pb, db = peak_positions(sigB, gB, maxn=24)

    vote_lags = []
    if len(pa) and len(pb):
        votes = np.zeros(len(Ls), float)
        for i in range(len(pa)):
            for j in range(len(pb)):
                dd = pb[j] - pa[i]
                if dd >= -90.5 and dd <= 90.5:
                    k = int(round(dd)) + 90
                    if 0 <= k < len(Ls):
                        votes[k] += min(da[i], db[j])
        votes = np.convolve(votes, np.array([0.25, 0.5, 0.25]), mode="same")
        vv = correlation_candidates(Ls, votes, k=3, sep=3)
        vote_lags = [float(vf) for vf, _, _ in vv]

    for vf in vote_lags:
        if all(abs(round(vf) - round(c)) >= 2 for c in candidates):
            candidates.append(vf)
        if len(candidates) >= 5:
            break
    if not candidates:
        candidates = [float(Ls[int(np.argmax(cs))])]

    X = np.polynomial.chebyshev.chebvander(2.0 * x / (n - 1.0) - 1.0, 3)
    results = [fit_candidate(fAr, fBr, Araw, Braw, Tclip, wT, hT, X, x, v0)
               for v0 in candidates[:5]]

    common = min(r["sigma"] for r in results)
    common = max(common, 1e-6)

    best_v = results[0]["v"]
    best_score = np.inf
    for r in results:
        wscore = r["tell"] * r["valid"]
        den = float(wscore.sum())
        if den < 1e-8:
            continue
        zz = r["z"] / common
        e = np.minimum(zz * zz, 9.0)
        score = float((wscore * e).sum() / den)
        score += 0.05 * (np.clip(r["s"], 0.0, 2.0) - 1.0) ** 2
        if score < best_score:
            best_score = score
            best_v = r["v"]

    return float(best_v * STEP)
