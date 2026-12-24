import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

STEP = 800.0


def _mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def _tukey(z, c=4.5):
    u = np.abs(z) / c
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def _solve_wls(M, y, w):
    w = np.maximum(np.asarray(w, float), 0.0)
    if w.sum() < 1e-12:
        return np.zeros(M.shape[1])
    sw = np.sqrt(w)
    Mw = M * sw[:, None]
    yw = y * sw
    H = Mw.T @ Mw
    b = Mw.T @ yw
    dg = np.diag(H).copy()
    lam = 1e-8 * (np.max(dg) + 1e-12)
    H[np.diag_indices_from(H)] += lam
    try:
        return np.linalg.solve(H, b)
    except Exception:
        return np.linalg.lstsq(Mw, yw, rcond=None)[0]


def _local_smooth(y, good, sigma=25.0):
    m = good.astype(float)
    den = gaussian_filter1d(m, sigma, mode="nearest")
    num = gaussian_filter1d(y * m, sigma, mode="nearest")
    return num / np.maximum(den, 1e-5)


def _find_lines(h, good, T, maxn=36):
    n = len(h)
    use = good & (T > 0.985)
    if use.sum() < 30:
        use = good & (T > 0.90)
    if use.sum() < 30:
        use = good
    sc = _mad(h[use]) if use.sum() else 1e-3
    sm = gaussian_filter1d(h, 0.7, mode="nearest")
    thr = max(2.8 * sc, 0.008)
    idx = []
    for i in range(2, n - 2):
        if use[i] and sm[i] < sm[i - 1] and sm[i] <= sm[i + 1] and -sm[i] > thr and T[i] > 0.985:
            idx.append(i)
    idx.sort(key=lambda i: sm[i])
    pos, dep = [], []
    for i in idx:
        if any(abs(i - p) < 2.5 for p in pos):
            continue
        den = sm[i - 1] - 2.0 * sm[i] + sm[i + 1]
        sh = 0.5 * (sm[i - 1] - sm[i + 1]) / den if den > 1e-12 else 0.0
        sh = float(np.clip(sh, -0.7, 0.7))
        pos.append(i + sh)
        dep.append(max(float(-sm[i]), 1e-6))
        if len(pos) >= maxn:
            break
    return np.asarray(pos, float), np.asarray(dep, float)


def _peaks(Ls, c, k=3, sep=1.5):
    if len(c) < 3:
        return []
    loc = [i for i in range(1, len(c) - 1) if c[i] >= c[i - 1] and c[i] > c[i + 1]]
    if not loc:
        loc = [int(np.argmax(c))]
    loc = sorted(set(loc), key=lambda i: -c[i])
    step = float(Ls[1] - Ls[0]) if len(Ls) > 1 else 1.0
    out = []
    for i in loc:
        den = c[i - 1] - 2.0 * c[i] + c[i + 1]
        sh = 0.5 * (c[i - 1] - c[i + 1]) / den if den < -1e-14 else 0.0
        sh = float(np.clip(sh, -0.6, 0.6))
        v = float(Ls[i]) + step * sh
        if all(abs(v - q) >= sep for q in out):
            out.append(v)
        if len(out) >= k:
            break
    return out


def _line_match_score(v, pa, da, pb, db):
    if len(pa) == 0 or len(pb) == 0:
        return 0.0
    ma = 0.0
    mb = 0.0
    for p, w in zip(pa, da):
        dd = np.min(np.abs(pb - (p + v)))
        if dd < 1.2:
            ma += w * np.exp(-0.5 * (dd / 0.6) ** 2)
    for p, w in zip(pb, db):
        dd = np.min(np.abs(pa - (p - v)))
        if dd < 1.2:
            mb += w * np.exp(-0.5 * (dd / 0.6) ** 2)
    den = float(da.sum() + db.sum())
    return float((ma + mb) / max(den, 1e-12))


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n == 0:
        return 0.0

    x = np.arange(n, dtype=float)
    Tc = np.clip(np.nan_to_num(T, nan=1.0), 0.02, 1.0)
    tlog = np.log(Tc)

    Araw = np.maximum(np.nan_to_num(A, nan=0.01), 0.008)
    Braw = np.maximum(np.nan_to_num(B, nan=0.01), 0.008)
    yA = np.clip(np.log(Araw), -5.5, 3.0)
    yB = np.clip(np.log(Braw), -5.5, 3.0)

    # Telluric-corrected high-pass signals for detection and candidate search.
    good = Tc > 0.20
    if good.sum() < 80:
        good = np.ones(n, bool)
    cA = yA - tlog
    cB = yB - tlog
    baseA = _local_smooth(cA, good, 25.0)
    baseB = _local_smooth(cB, good, 25.0)
    hA = (cA - baseA) * good
    hB = (cB - baseB) * good

    pa, da = _find_lines(hA, good, Tc, maxn=38)
    pb, db = _find_lines(hB, good, Tc, maxn=38)

    candidates = []

    # Pairwise line-centre translation votes.
    grid_step = 0.25
    Lmin, Lmax = -90.0, 90.0
    nb = int(round((Lmax - Lmin) / grid_step)) + 1
    hist = np.zeros(nb, float)
    if len(pa) and len(pb):
        for i in range(len(pa)):
            for j in range(len(pb)):
                lag = pb[j] - pa[i]
                if Lmin <= lag <= Lmax:
                    ratio = np.log((da[i] + 0.02) / (db[j] + 0.02))
                    pw = min(da[i], db[j], 1.5) * (0.3 + 0.7 * np.exp(-0.5 * (ratio / 0.9) ** 2))
                    k = int(round((lag - Lmin) / grid_step))
                    if 0 <= k < nb:
                        hist[k] += pw
        hs = gaussian_filter1d(hist, 1.2, mode="nearest")
        if hs.max() > 1e-8:
            Lg = Lmin + grid_step * np.arange(nb)
            candidates.extend(_peaks(Lg, hs, k=3, sep=1.5))

    # Global CCF and derivative-CCF backup candidates.
    scA = max(_mad(hA[good]), 1e-4)
    scB = max(_mad(hB[good]), 1e-4)
    fa = np.where(good, np.clip(hA, -4.0 * scA, 4.0 * scA), 0.0)
    fb = np.where(good, np.clip(hB, -4.0 * scB, 4.0 * scB), 0.0)
    N = 2 * n
    cc = np.fft.irfft(np.conj(np.fft.rfft(fa, N)) * np.fft.rfft(fb, N), N)
    Ls = np.arange(-90, 91)
    vals = cc[Ls % N] / np.sqrt(np.maximum(n - np.abs(Ls), 1.0))
    candidates.extend(_peaks(Ls, vals, k=2, sep=2.0))

    gA = np.gradient(hA) * good
    gB = np.gradient(hB) * good
    sgA = max(_mad(gA[good]), 1e-4)
    sgB = max(_mad(gB[good]), 1e-4)
    gA = np.clip(gA, -4.0 * sgA, 4.0 * sgA)
    gB = np.clip(gB, -4.0 * sgB, 4.0 * sgB)
    gc = np.fft.irfft(np.conj(np.fft.rfft(gA, N)) * np.fft.rfft(gB, N), N)
    gvals = gc[Ls % N] / np.sqrt(np.maximum(n - np.abs(Ls), 1.0))
    candidates.extend(_peaks(Ls, gvals, k=1, sep=2.0))

    uniq = []
    for v in candidates:
        if not np.isfinite(v) or v < -91.0 or v > 91.0:
            continue
        if all(abs(v - q) >= 1.5 for q in uniq):
            uniq.append(float(v))
    if not uniq:
        uniq = [0.0]
    candidates = uniq[:4]

    # Log-flux template model with continuum and stationary telluric nuisance.
    spl = CubicSpline(x, yA)
    dspl = spl.derivative()
    X = np.polynomial.chebyshev.chebvander(2.0 * x / max(n - 1, 1) - 1.0, 3)
    log30 = np.log(0.30)

    def refine(v0):
        v = float(v0)
        rob = np.ones(n, float)
        last_r = np.zeros(n)
        last_valid = np.ones(n, bool)
        last_wph = np.ones(n)
        last_sc = 1e-3

        for it in range(7):
            pos = x - v
            pc = np.clip(pos, 0.0, n - 1.0)
            edge = (pos >= 1.5) & (pos <= n - 2.5)
            tA = np.interp(pos, x, tlog)
            Tsh = np.exp(np.clip(tA, -8.0, 0.0))
            valid = edge & (Tc > 0.12) & (Tsh > 0.12)
            if valid.sum() < 120:
                valid = edge & (Tc > 0.03) & (Tsh > 0.03)
            if valid.sum() < 80:
                valid = edge
            T0 = spl(pc)
            D = -dspl(pc)
            d = yB - T0
            M = np.column_stack((X, tlog, tA, D))
            Asrc = np.exp(np.clip(T0, -7.0, 3.0))
            wph = (Asrc * Braw) / (Asrc + Braw + 1e-8)
            wph = np.maximum(wph, 1e-5)
            w = wph * valid * rob
            coef = _solve_wls(M, d, w)
            if not np.isfinite(coef).all():
                break
            dv = float(np.clip(coef[-1], -1.5, 1.5))
            v += dv
            resid = d - M @ coef
            z = resid * np.sqrt(np.maximum(wph * valid, 0.0))
            sel = valid & (Tc > 0.25) & (tA > np.log(0.25))
            if sel.sum() < 50:
                sel = valid
            sc = _mad(z[sel]) if sel.sum() else 1e-3
            rob = _tukey(z / max(sc, 1e-6), 4.5)
            last_r, last_valid, last_wph, last_sc = resid, valid, wph, max(sc, 1e-7)
            if abs(dv) < 2e-5 and it >= 3:
                break

        # Two fixed-velocity robust nuisance refits.
        for _ in range(2):
            pos = x - v
            pc = np.clip(pos, 0.0, n - 1.0)
            edge = (pos >= 1.5) & (pos <= n - 2.5)
            tA = np.interp(pos, x, tlog)
            Tsh = np.exp(np.clip(tA, -8.0, 0.0))
            valid = edge & (Tc > 0.12) & (Tsh > 0.12)
            if valid.sum() < 120:
                valid = edge & (Tc > 0.03) & (Tsh > 0.03)
            if valid.sum() < 80:
                valid = edge
            T0 = spl(pc)
            d = yB - T0
            M0 = np.column_stack((X, tlog, tA))
            Asrc = np.exp(np.clip(T0, -7.0, 3.0))
            wph = (Asrc * Braw) / (Asrc + Braw + 1e-8)
            wph = np.maximum(wph, 1e-5)
            w = wph * valid * rob
            coef = _solve_wls(M0, d, w)
            if not np.isfinite(coef).all():
                break
            r = d - M0 @ coef
            z = r * np.sqrt(np.maximum(wph * valid, 0.0))
            sel = valid & (Tc > 0.25) & (tA > log30)
            if sel.sum() < 50:
                sel = valid
            sc = _mad(z[sel]) if sel.sum() else 1e-3
            rob = _tukey(z / max(sc, 1e-6), 4.0)
            last_r, last_valid, last_wph, last_sc = r, valid, wph, max(sc, 1e-7)

        return {
            "v": float(v),
            "r": last_r,
            "valid": last_valid,
            "wph": last_wph,
            "scale": float(max(last_sc, 1e-7)),
        }

    fits = [refine(v0) for v0 in candidates]
    common = max(min(f["scale"] for f in fits), 1e-7)

    # Emphasis on pixels where B has genuine absorption, so sparse lines count.
    emphasis = 1.0 + 3.0 * np.clip(-hB, 0.0, 1.5)
    nline = len(pa) + len(pb)
    minline = min(len(pa), len(pb))
    if minline <= 6:
        line_weight = 3.0
    elif nline < 24:
        line_weight = 1.0
    else:
        line_weight = 0.3

    best_v = fits[0]["v"]
    best_score = np.inf
    for f in fits:
        valid = f["valid"]
        if valid.sum() < 40:
            continue
        z = f["r"] * np.sqrt(np.maximum(f["wph"] * valid, 0.0)) / common
        e = np.minimum(z * z, 25.0)
        vw = valid * emphasis
        den = float(vw.sum())
        if den < 1e-8:
            continue
        base_score = float((vw * e).sum() / den)
        base_score += 0.02 * (1.0 - float(valid.mean()))
        lm = _line_match_score(f["v"], pa, da, pb, db)
        total = base_score - line_weight * lm
        if total < best_score:
            best_score = total
            best_v = f["v"]

    return float(best_v * STEP)
