import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

STEP = 800.0
LS = np.arange(-90, 91, dtype=float)


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    return float(1.4826 * np.median(np.abs(x - np.median(x))) + 1e-9)


def tukey(z, c=4.5):
    u = np.abs(z) / c
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def local_smooth(y, mask, sigma):
    m = mask.astype(float)
    den = gaussian_filter1d(m, sigma, mode="nearest")
    num = gaussian_filter1d(y * m, sigma, mode="nearest")
    return num / np.maximum(den, 1e-4)


def telluric_alpha(y, t, Tc):
    good = Tc > 0.965
    if good.sum() < 60:
        return 1.0
    base = local_smooth(y, good, 25.0)
    deep = (Tc < 0.90) & (Tc > 0.03)
    if deep.sum() < 6:
        return 1.0
    q = (y[deep] - base[deep]) / t[deep]
    q = q[np.isfinite(q) & (q > 0.15) & (q < 2.3)]
    if q.size < 5:
        return 1.0
    return float(np.clip(np.median(q), 0.4, 1.8))


def highpass(u, mask, sigma=22.0):
    if mask.sum() < 100:
        mask = np.ones(len(u), bool)
    base = local_smooth(u, mask, sigma)
    return (u - base) * mask


def fast_corr(a, b):
    n = len(a)
    N = 2 * n
    cc = np.fft.irfft(np.conj(np.fft.rfft(a, N)) * np.fft.rfft(b, N), N)
    ea = np.r_[0.0, np.cumsum(a * a)]
    eb = np.r_[0.0, np.cumsum(b * b)]
    out = np.full(len(LS), -2.0)
    for j, L0 in enumerate(LS):
        L = int(L0)
        if L >= 0:
            va = ea[n - L]
            vb = eb[n] - eb[L]
            val = cc[L]
        else:
            k = -L
            va = ea[n] - ea[k]
            vb = eb[n - k]
            val = cc[N - k]
        den = np.sqrt(max(va, 0.0) * max(vb, 0.0))
        if den > 1e-12:
            out[j] = val / den
    return out


def peak_list(c, k=3, sep=2.0):
    c = np.nan_to_num(np.asarray(c, float), nan=-2.0)
    if len(c) < 3:
        return []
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
        v = float(LS[i]) + sh
        if all(abs(v - q) >= sep for q in out):
            out.append(v)
        if len(out) >= k:
            break
    return out


def line_votes(hA, hB, maskA, maskB):
    sa = gaussian_filter1d(np.clip(-hA, 0.0, 5.0), 0.8, mode="nearest")
    sb = gaussian_filter1d(np.clip(-hB, 0.0, 5.0), 0.8, mode="nearest")

    def centres(s, m):
        vals = s[m]
        if vals.size < 20:
            return np.array([]), np.array([])
        thr = max(2.6 * mad(vals), 0.015)
        idx = [i for i in range(2, len(s) - 2)
               if m[i] and s[i] > s[i - 1] and s[i] >= s[i + 1] and s[i] > thr]
        idx.sort(key=lambda i: -s[i])
        pos, dep = [], []
        for i in idx:
            if any(abs(i - p) < 2.0 for p in pos):
                continue
            den = s[i - 1] - 2.0 * s[i] + s[i + 1]
            sh = 0.5 * (s[i - 1] - s[i + 1]) / den if den < -1e-12 else 0.0
            pos.append(i + float(np.clip(sh, -0.6, 0.6)))
            dep.append(max(float(s[i]), 1e-5))
            if len(pos) >= 18:
                break
        return np.asarray(pos), np.asarray(dep)

    pa, da = centres(sa, maskA)
    pb, db = centres(sb, maskB)
    if len(pa) == 0 or len(pb) == 0:
        return []
    votes = np.zeros(len(LS), float)
    for i in range(len(pa)):
        for j in range(len(pb)):
            lag = pb[j] - pa[i]
            if -90.0 <= lag <= 90.0:
                kk = int(round(lag)) + 90
                votes[kk] += min(da[i], db[j])
    votes = np.convolve(votes, np.array([0.25, 0.5, 0.25]), mode="same")
    return peak_list(votes, k=1, sep=2.0)


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n < 128:
        return 0.0

    x = np.arange(n, dtype=float)
    Tc = np.clip(np.nan_to_num(T, nan=1.0), 0.025, 1.0)
    t = np.log(Tc)
    Araw = np.maximum(np.nan_to_num(A, nan=0.01), 0.008)
    Braw = np.maximum(np.nan_to_num(B, nan=0.01), 0.008)

    yA = np.clip(np.log(Araw), -6.0, 3.0)
    yB = np.clip(np.log(Braw), -6.0, 3.0)

    aA = telluric_alpha(yA, t, Tc)
    aB = telluric_alpha(yB, t, Tc)

    ucA = np.clip(yA - aA * t, -6.0, 3.0)
    ucB = np.clip(yB - aB * t, -6.0, 3.0)

    # Reliable telluric pixels; deep saturated telluric cores get negligible weight.
    rel = np.clip((Tc - 0.06) / 0.25, 0.04, 1.0)

    # Photon variance after multiplicative telluric correction.
    varA = np.clip(Araw * Tc ** (-2.0 * aA), 0.01, 200.0)
    varB = np.clip(Braw * Tc ** (-2.0 * aB), 0.01, 200.0)

    # Interpolated templates only across very deep telluric cores.
    goodT = Tc > 0.20
    if goodT.sum() > 60:
        ucAt = np.interp(x, x[goodT], ucA[goodT])
        ucBt = np.interp(x, x[goodT], ucB[goodT])
    else:
        ucAt = ucA.copy()
        ucBt = ucB.copy()

    UAobs = np.exp(np.clip(ucA, -6.0, 3.0))
    UBobs = np.exp(np.clip(ucB, -6.0, 3.0))
    UAtpl = np.exp(np.clip(ucAt, -6.0, 3.0))
    UBtpl = np.exp(np.clip(ucBt, -6.0, 3.0))

    # High-passed log spectra for robust global lag search.
    msearch = rel > 0.20
    hA = highpass(ucA, msearch)
    hB = highpass(ucB, msearch)
    sA = max(mad(hA[msearch]) if msearch.sum() > 50 else mad(hA), 1e-4)
    sB = max(mad(hB[msearch]) if msearch.sum() > 50 else mad(hB), 1e-4)
    hA = np.clip(hA, -4.5 * sA, 4.5 * sA)
    hB = np.clip(hB, -4.5 * sB, 4.5 * sB)

    c0 = fast_corr(hA, hB)
    pa = np.clip(-hA, 0.0, 4.5 * sA)
    pb = np.clip(-hB, 0.0, 4.5 * sB)
    ca = fast_corr(pa, pb)

    gA = np.gradient(pa)
    gB = np.gradient(pb)
    sgA = max(mad(gA), 1e-5)
    sgB = max(mad(gB), 1e-5)
    gA = np.clip(gA, -4.0 * sgA, 4.0 * sgA)
    gB = np.clip(gB, -4.0 * sgB, 4.0 * sgB)
    cg = fast_corr(gA, gB)

    cand = []
    for v in peak_list(c0, k=3, sep=2.5):
        cand.append(v)
    for v in peak_list(ca, k=2, sep=2.5):
        cand.append(v)
    for v in peak_list(cg, k=1, sep=2.5):
        cand.append(v)
    for v in line_votes(hA, hB, msearch, msearch):
        cand.append(v)

    uniq = []
    for v in cand:
        if np.isfinite(v) and -89.0 <= v <= 89.0:
            if all(abs(v - q) >= 2.0 for q in uniq):
                uniq.append(float(v))
    if not uniq:
        return 0.0
    candidates = uniq[:5]

    X = np.polynomial.chebyshev.chebvander(2.0 * x / max(n - 1.0, 1.0) - 1.0, 4)

    def fit_dir(Utpl, Utar, relTpl, relTar, varTpl, varTar, v0):
        spl = CubicSpline(x, Utpl)
        dspl = spl.derivative()
        v = float(np.clip(v0, -89.0, 89.0))
        c = np.zeros(X.shape[1])
        c[0] = 1.0
        rob = np.ones(n, float)

        def eval_at(vv, cc, rrob, final=False):
            pos = x - vv
            pc = np.clip(pos, 0.0, n - 1.0)
            edge = (pos >= 2.0) & (pos <= n - 3.0)
            rsrc = np.interp(pos, x, relTpl)
            valid = edge & (relTar > 0.035) & (rsrc > 0.035)
            if valid.sum() < 90:
                valid = edge
            Tval = spl(pc)
            D = -dspl(pc)
            P = X @ cc
            Pc = np.clip(P, 0.12, 6.0)
            vt = np.interp(pos, x, varTpl)
            vt = np.clip(vt, 0.01, 200.0)
            vv0 = varTar + (Pc * Pc) * vt
            wbase = valid * relTar * rsrc / np.maximum(vv0, 0.01)
            w = wbase * rrob
            r = Utar - P * Tval
            return pos, pc, valid, rsrc, Tval, D, P, wbase, w, r

        for it in range(8):
            pos, pc, valid, rsrc, Tval, D, P, wbase, w, r = eval_at(v, c, rob)
            if w.sum() < 1e-10:
                break
            M = np.column_stack((X * Tval[:, None], P * D))
            sw = np.sqrt(np.maximum(w, 0.0))
            Mw = M * sw[:, None]
            yw = r * sw
            H = Mw.T @ Mw
            b = Mw.T @ yw
            dg = np.diag(H)
            H[np.diag_indices_from(H)] += 1e-9 * (np.max(dg) + 1e-12)
            try:
                sol = np.linalg.solve(H, b)
            except Exception:
                sol = np.linalg.lstsq(Mw, yw, rcond=None)[0]
            if not np.isfinite(sol).all():
                break
            dc = sol[:-1]
            dv = float(np.clip(sol[-1], -2.0, 2.0))
            c = c + dc
            v = float(np.clip(v + dv, -89.0, 89.0))

            # Approximate new residual for robust weighting.
            r_new = r - M @ sol
            z = np.abs(r_new) * np.sqrt(np.maximum(wbase, 0.0))
            sel = valid & (relTar > 0.18) & (rsrc > 0.18)
            if sel.sum() < 60:
                sel = valid
            sc = mad(z[sel]) if sel.sum() else 1e-4
            if it >= 1:
                rob = tukey(z / max(sc, 1e-6), 4.5)
            if abs(dv) < 2e-5 and it >= 3:
                break

        # Fixed-velocity robust refit of the smooth continuum ratio.
        for _ in range(3):
            pos, pc, valid, rsrc, Tval, D, P, wbase, w, r = eval_at(v, c, rob)
            if w.sum() < 1e-10:
                break
            M0 = X * Tval[:, None]
            sw = np.sqrt(np.maximum(w, 0.0))
            Mw = M0 * sw[:, None]
            yw = r * sw
            H = Mw.T @ Mw
            b = Mw.T @ yw
            dg = np.diag(H)
            H[np.diag_indices_from(H)] += 1e-9 * (np.max(dg) + 1e-12)
            try:
                c = np.linalg.solve(H, b)
            except Exception:
                c = np.linalg.lstsq(Mw, yw, rcond=None)[0]
            if not np.isfinite(c).all():
                break
            pos, pc, valid, rsrc, Tval, D, P, wbase, w, r = eval_at(v, c, rob)
            z = np.abs(r) * np.sqrt(np.maximum(wbase, 0.0))
            sel = valid & (relTar > 0.18) & (rsrc > 0.18)
            if sel.sum() < 60:
                sel = valid
            sc = mad(z[sel]) if sel.sum() else 1e-4
            rob = tukey(z / max(sc, 1e-6), 4.2)

        pos, pc, valid, rsrc, Tval, D, P, wbase, w, r = eval_at(v, c, rob)
        z = np.abs(r) * np.sqrt(np.maximum(wbase, 0.0))
        sel = valid & (relTar > 0.15) & (rsrc > 0.15)
        if sel.sum() < 60:
            sel = valid
        sc = mad(z[sel]) if sel.sum() else 1e-4
        return {
            "v": float(v), "r": r, "wbase": wbase, "valid": valid,
            "rsrc": rsrc, "scale": float(max(sc, 1e-7)),
        }

    fits = [fit_dir(UAtpl, UBobs, rel, rel, varA, varB, v0) for v0 in candidates]
    fits = [f for f in fits if f["valid"].sum() >= 80]
    if not fits:
        return 0.0

    common = max(float(min(f["scale"] for f in fits)), 1e-6)
    # Absorption emphasis keeps sparse genuine lines from being washed out.
    emph = 1.0 + 4.0 * np.clip(-hB, 0.0, 0.9)

    best = fits[0]
    best_score = np.inf
    delta = 5.0
    for f in fits:
        valid = f["valid"]
        ww = f["wbase"] * valid * emph
        den = float(ww.sum())
        if den < 1e-9:
            continue
        z = np.abs(f["r"]) * np.sqrt(np.maximum(f["wbase"], 0.0)) / common
        z = np.minimum(z, 40.0)
        rho = np.where(z <= delta, 0.5 * z * z, delta * (z - 0.5 * delta))
        score = float((ww * rho).sum() / den)
        score += 0.015 * (1.0 - float(valid.mean()))
        if score < best_score:
            best_score = score
            best = f

    vbest = best["v"]

    # Symmetric forward-backward refinement cancels part of the interpolation bias.
    rev = fit_dir(UBtpl, UAobs, rel, rel, varB, varA, -vbest)
    vback = -rev["v"]
    if (np.isfinite(vback) and abs(vback - vbest) < 0.9 and
            rev["scale"] < 2.2 * max(best["scale"], 1e-7)):
        vbest = 0.5 * (vbest + vback)

    return float(np.clip(vbest, -90.0, 90.0) * STEP)
