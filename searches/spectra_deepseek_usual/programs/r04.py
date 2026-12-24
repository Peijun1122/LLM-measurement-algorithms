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


def solve_wls(M, y, w):
    sw = np.sqrt(np.maximum(w, 1e-14))
    Mw = M * sw[:, None]
    yw = y * sw
    H = Mw.T @ Mw
    b = Mw.T @ yw
    lam = 1e-9 * (np.max(np.diag(H)) + 1.0)
    H[np.diag_indices_from(H)] += lam
    try:
        return np.linalg.solve(H, b)
    except Exception:
        return np.linalg.lstsq(Mw, yw, rcond=None)[0]


def weighted_corr(a, b, w):
    sw = float(w.sum())
    if sw < 1e-7:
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


def local_smooth(y, mask, sigma=38.0):
    m = mask.astype(float)
    den = gaussian_filter1d(m, sigma, mode="nearest")
    num = gaussian_filter1d(y * m, sigma, mode="nearest")
    return num / np.maximum(den, 1e-4)


def peaks_of_curve(Ls, c, k=3, sep=4):
    loc = []
    for i in range(1, len(c) - 1):
        if c[i] >= c[i - 1] and c[i] > c[i + 1]:
            loc.append(i)
    if not loc:
        loc = [int(np.argmax(c))]
    loc = sorted(set(loc), key=lambda i: -c[i])
    out = []
    for i in loc:
        if i > 0 and i < len(c) - 1:
            den = c[i - 1] - 2.0 * c[i] + c[i + 1]
            sh = 0.5 * (c[i - 1] - c[i + 1]) / den if den < -1e-12 else 0.0
            sh = float(np.clip(sh, -0.6, 0.6))
        else:
            sh = 0.0
        v = float(Ls[i]) + sh
        if all(abs(v - q) >= sep for q in out):
            out.append(v)
        if len(out) >= k:
            break
    return out


def troughs_of_curve(Ls, c, k=2, sep=4):
    return peaks_of_curve(Ls, -c, k=k, sep=sep)


def line_peaks(sig, mask, maxn=22):
    sm = gaussian_filter1d(sig, 1.0, mode="nearest")
    vals = sm[mask]
    if vals.size < 20:
        return np.array([]), np.array([])
    # absorption has negative high-pass signal
    thr = max(3.2 * mad(vals), 0.015)
    idx = []
    for i in range(1, len(sm) - 1):
        if mask[i] and sm[i] < sm[i - 1] and sm[i] <= sm[i + 1] and -sm[i] > thr:
            idx.append(i)
    if not idx:
        return np.array([]), np.array([])
    idx = sorted(idx, key=lambda i: sm[i])
    pos, dep = [], []
    for i in idx:
        if any(abs(i - q) < 2.0 for q in pos):
            continue
        den = sm[i - 1] - 2.0 * sm[i] + sm[i + 1]
        sh = 0.5 * (sm[i - 1] - sm[i + 1]) / den if den > 1e-12 else 0.0
        sh = float(np.clip(sh, -0.7, 0.7))
        pos.append(i + sh)
        dep.append(max(-float(sm[i]), 1e-6))
        if len(pos) >= maxn:
            break
    return np.asarray(pos), np.asarray(dep)


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    x = np.arange(n, dtype=float)

    Tc = np.clip(np.nan_to_num(T, nan=1.0), 0.025, 1.0)
    t = np.log(Tc)
    Araw = np.maximum(np.nan_to_num(A, nan=0.01), 0.012)
    Braw = np.maximum(np.nan_to_num(B, nan=0.01), 0.012)

    # subtract T once; residual depth differences are fitted later on both nights
    yA = np.log(Araw) - t
    yB = np.log(Braw) - t
    yA = np.clip(yA, -6.0, 3.0)
    yB = np.clip(yB, -6.0, 3.0)

    mask = Tc > 0.12
    if mask.sum() < 80:
        mask = np.ones(n, bool)
    wsearch = np.where(mask, np.clip(Tc, 0.15, 1.0), 0.0)

    smA = local_smooth(yA, mask, 38.0)
    smB = local_smooth(yB, mask, 38.0)
    fA = (yA - smA) * mask
    fB = (yB - smB) * mask

    # robust amplitude clipping only for candidate search
    scA = max(mad(fA[mask]), 1e-4)
    scB = max(mad(fB[mask]), 1e-4)
    fAc = np.clip(fA, -5.0 * scA, 5.0 * scA)
    fBc = np.clip(fB, -5.0 * scB, 5.0 * scB)

    # common stationary absorption (missed tellurics / joins): only used for extra candidates
    thrA = 1.6 * scA
    thrB = 1.6 * scB
    common = (fA < -thrA) & (fB < -thrB)
    w_supp = wsearch * np.where(common, 0.12, 1.0)

    Ls = np.arange(-90, 91)
    corr = np.full(len(Ls), -2.0)
    corr_s = np.full(len(Ls), -2.0)
    l1 = np.full(len(Ls), 10.0)
    fAn = fAc / max(scA, 1e-5)
    fBn = fBc / max(scB, 1e-5)

    for j, L0 in enumerate(Ls):
        L = int(L0)
        if L >= 0:
            sl = np.s_[0:n - L]
            sr = np.s_[L:n]
        else:
            sl = np.s_[-L:n]
            sr = np.s_[0:n + L]
        aa, bb = fAc[sl], fBc[sr]
        wa, wb = wsearch[sl], wsearch[sr]
        ww = wa * wb
        corr[j] = weighted_corr(aa, bb, ww)
        ws = w_supp[sl] * w_supp[sr]
        corr_s[j] = weighted_corr(aa, bb, ws)
        sw = float(ww.sum())
        if sw > 1e-7:
            l1[j] = float((ww * np.abs(fAn[sl] - fBn[sr])).sum() / sw)
        if sw > 1e-7:
            ww2 = wsearch[sl] * wsearch[sr]
            corr[j] = weighted_corr(aa, bb, ww2)
            corr_s[j] = weighted_corr(aa, bb, w_supp[sl] * w_supp[sr])

    cand = []
    for v in peaks_of_curve(Ls, corr, k=3, sep=4):
        cand.append(float(v))
    for v in troughs_of_curve(Ls, l1, k=2, sep=4):
        cand.append(float(v))
    for v in peaks_of_curve(Ls, corr_s, k=2, sep=4):
        cand.append(float(v))

    # derivative correlation adds sharp-line discrimination
    gA = np.gradient(fAc) * mask
    gB = np.gradient(fBc) * mask
    cg = mad(gA[mask])
    gA = np.clip(gA, -4.0 * cg, 4.0 * cg) if cg > 0 else gA
    gB = np.clip(gB, -4.0 * cg, 4.0 * cg) if cg > 0 else gB
    gcorr = np.full(len(Ls), -2.0)
    for j, L0 in enumerate(Ls):
        L = int(L0)
        if L >= 0:
            sl, sr = np.s_[0:n - L], np.s_[L:n]
        else:
            sl, sr = np.s_[-L:n], np.s_[0:n + L]
        ww = wsearch[sl] * wsearch[sr]
        gcorr[j] = weighted_corr(gA[sl], gB[sr], ww)
    for v in peaks_of_curve(Ls, gcorr, k=1, sep=4):
        cand.append(float(v))

    # translation votes from paired absorption-line centres
    pa, da = line_peaks(fA, mask, maxn=20)
    pb, db = line_peaks(fB, mask, maxn=20)
    if len(pa) and len(pb):
        votes = np.zeros(len(Ls), float)
        for i in range(len(pa)):
            for j in range(len(pb)):
                dd = pb[j] - pa[i]
                if -90.5 <= dd <= 90.5:
                    k = int(round(dd)) + 90
                    if 0 <= k < len(Ls):
                        votes[k] += min(da[i], db[j])
        votes = np.convolve(votes, np.array([0.25, 0.5, 0.25]), mode="same")
        for v in peaks_of_curve(Ls, votes, k=2, sep=4):
            cand.append(float(v))

    if not cand:
        cand = [float(Ls[int(np.argmax(corr))])]

    # deduplicate and keep at most 5 candidates
    uniq = []
    for v in cand:
        if all(abs(v - q) >= 2.5 for q in uniq):
            uniq.append(float(v))
    # if too many, keep the ones with best combined cheap evidence
    while len(uniq) > 5:
        uniq.pop()
    candidates = uniq[:5]

    # exact log-ratio template model: yB(x)-yA(x-v) = poly + b*t(x) + a*t(x-v)
    spl = CubicSpline(x, yA)
    dspl = spl.derivative()
    X = np.polynomial.chebyshev.chebvander(2.0 * x / (n - 1.0) - 1.0, 3)
    t_shift = t
    B_flux = Braw

    def refine(v0):
        v = float(v0)
        rob = np.ones(n, float)
        last_resid = None
        last_valid = None
        last_wph = None
        last_base = None

        for it in range(8):
            pos = x - v
            valid = (pos >= 1.0) & (pos <= n - 2.0)
            pc = np.clip(pos, 0.0, n - 1.0)
            ash = spl(pc)
            # raw shifted A flux for photon weighting
            Asrc = np.exp(np.clip(ash + np.interp(pos, x, t), -8.0, 3.0))
            wph = (Asrc * B_flux) / (Asrc + B_flux + 1e-5)
            wph = np.maximum(wph, 1e-6)
            g = dspl(pc)
            d = yB - ash
            tsh = np.interp(pos, x, t_shift)
            M = np.column_stack((X, t_shift, tsh, g))
            w = wph * valid * rob
            sol = solve_wls(M, d, w)
            if not np.isfinite(sol).all():
                break
            dv_raw = float(sol[-1])
            dv = float(np.clip(dv_raw, -1.5, 1.5))
            resid = d - M @ sol
            z = resid * np.sqrt(wph * valid)
            sel = valid & (Tc > 0.25)
            sc = mad(z[sel]) if sel.sum() > 30 else mad(z[valid])
            rob = tukey(z / max(sc, 1e-6), 4.5)
            v += dv
            last_resid, last_valid, last_wph = resid, valid, wph
            if abs(dv) < 2e-5 and it >= 3:
                break

        # final robust linear refit at converged v (3 iterations)
        vv = v
        rr = rob
        for _ in range(3):
            pos = x - vv
            valid = (pos >= 1.0) & (pos <= n - 2.0)
            pc = np.clip(pos, 0.0, n - 1.0)
            ash = spl(pc)
            Asrc = np.exp(np.clip(ash + np.interp(pos, x, t), -8.0, 3.0))
            wph = np.maximum((Asrc * B_flux) / (Asrc + B_flux + 1e-5), 1e-6)
            tsh = np.interp(pos, x, t_shift)
            M0 = np.column_stack((X, t_shift, tsh))
            d = yB - ash
            w = wph * valid * rr
            sol0 = solve_wls(M0, d, w)
            if not np.isfinite(sol0).all():
                break
            resid = d - M0 @ sol0
            z = resid * np.sqrt(wph * valid)
            sel = valid & (Tc > 0.25)
            sc = mad(z[sel]) if sel.sum() > 30 else mad(z[valid])
            rr = tukey(z / max(sc, 1e-6), 4.0)

        z = resid * np.sqrt(np.maximum(wph * valid, 0.0))
        sel = valid & (Tc > 0.25)
        sc = mad(z[sel]) if sel.sum() > 30 else mad(z[valid])
        return {
            "v": float(vv), "resid": resid, "valid": valid, "wph": wph,
            "z": z, "sc": float(max(sc, 1e-7)), "Tc": Tc
        }

    results = [refine(v0) for v0 in candidates]

    common = max(min(r["sc"] for r in results), 1e-7)
    best_v = results[0]["v"]
    best_score = np.inf

    for r in results:
        valid = r["valid"]
        if valid.sum() < 50:
            continue
        z = np.abs(r["z"]) / common
        # winsorized Huber: linear tail keeps sparse star lines influential,
        # while clipping only extreme cosmic/join artefacts to 25 sigma
        z = np.minimum(z, 25.0)
        kappa = 2.5
        rho = np.where(z <= kappa, 0.5 * z * z, kappa * (z - 0.5 * kappa))
        # sum over pixels rather than photon weights: z is already standardized
        score = float(rho[valid].mean())
        # tiny penalty for excluding too many edge pixels or using wild T terms
        score += 0.02 * (1.0 - valid.mean())
        if score < best_score:
            best_score = score
            best_v = r["v"]

    return float(best_v * STEP)
