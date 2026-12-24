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


def _wls(M, y, w):
    w = np.maximum(np.asarray(w, float), 0.0)
    if w.sum() < 1e-12:
        return np.zeros(M.shape[1])
    sw = np.sqrt(w)
    Mw = M * sw[:, None]
    yw = y * sw
    H = Mw.T @ Mw
    b = Mw.T @ yw
    d = np.diag(H)
    lam = 1e-8 * (np.max(d) + 1e-12)
    H[np.diag_indices_from(H)] += lam
    try:
        return np.linalg.solve(H, b)
    except Exception:
        return np.linalg.lstsq(Mw, yw, rcond=None)[0]


def _corr_fft(a, b, mask):
    n = len(a)
    aa = np.where(mask, a, 0.0).astype(float, copy=True)
    bb = np.where(mask, b, 0.0).astype(float, copy=True)
    if mask.sum() > 10:
        aa = (aa - aa[mask].mean()) * mask
        bb = (bb - bb[mask].mean()) * mask
    N = 2 * n
    cc = np.fft.irfft(np.conj(np.fft.rfft(aa, N)) * np.fft.rfft(bb, N), N)
    ca = np.r_[0.0, np.cumsum(aa * aa)]
    cb = np.r_[0.0, np.cumsum(bb * bb)]
    Ls = np.arange(-90, 91)
    out = np.full(len(Ls), -2.0, float)
    for j, L0 in enumerate(Ls):
        L = int(L0)
        if L >= 0:
            ea = ca[n - L] - ca[0]
            eb = cb[n] - cb[L]
            val = cc[L]
        else:
            k = -L
            ea = ca[n] - ca[k]
            eb = cb[n - k] - cb[0]
            val = cc[N - k]
        den = np.sqrt(max(ea, 0.0) * max(eb, 0.0))
        if den > 1e-12:
            out[j] = val / den
    return Ls, np.clip(out, -1.0, 1.0)


def _peaks(Ls, c, k=3, sep=2.0):
    c = np.nan_to_num(np.asarray(c, float), nan=-2.0)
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


def _telluric_scale(y, t, T):
    deep = (T < 0.90) & (t < -0.03)
    if deep.sum() < 8:
        return 0.0
    base = y.copy()
    m = (T > 0.98).astype(float)
    den = gaussian_filter1d(m, 25.0, mode="nearest")
    num = gaussian_filter1d(y * m, 25.0, mode="nearest")
    sm = num / np.maximum(den, 1e-5)
    r = y - sm
    q = r[deep] / t[deep]
    q = q[np.isfinite(q) & (np.abs(q) < 4.0)]
    if q.size < 5:
        return 1.0
    return float(np.clip(np.median(q), 0.0, 2.5))


def _line_centres(sig, mask, maxn=28):
    sm = gaussian_filter1d(sig, 0.7, mode="nearest")
    vals = sm[mask]
    if vals.size < 20:
        return np.array([]), np.array([])
    thr = max(2.6 * _mad(vals), 0.006)
    idx = []
    for i in range(2, len(sm) - 2):
        if mask[i] and sm[i] > sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > thr:
            idx.append(i)
    idx.sort(key=lambda i: -sm[i])
    pos, dep = [], []
    for i in idx:
        if any(abs(i - p) < 2.2 for p in pos):
            continue
        den = sm[i - 1] - 2.0 * sm[i] + sm[i + 1]
        sh = 0.5 * (sm[i - 1] - sm[i + 1]) / den if den < -1e-12 else 0.0
        sh = float(np.clip(sh, -0.7, 0.7))
        pos.append(i + sh)
        dep.append(max(float(sm[i]), 1e-6))
        if len(pos) >= maxn:
            break
    return np.asarray(pos), np.asarray(dep)


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n == 0:
        return 0.0

    x = np.arange(n, dtype=float)
    Tc = np.clip(np.nan_to_num(T, nan=1.0), 0.03, 1.0)
    t = np.log(Tc)
    Araw = np.maximum(np.nan_to_num(A, nan=0.01), 0.008)
    Braw = np.maximum(np.nan_to_num(B, nan=0.01), 0.008)
    yA = np.clip(np.log(Araw), -5.5, 2.5)
    yB = np.clip(np.log(Braw), -5.5, 2.5)

    # Remove the night-dependent mean telluric depth before any search.
    aA = _telluric_scale(yA, t, Tc)
    aB = _telluric_scale(yB, t, Tc)
    cA = np.clip(yA - aA * t, -5.5, 2.5)
    cB = np.clip(yB - aB * t, -5.5, 2.5)

    good = Tc > 0.22
    if good.sum() < 100:
        good = Tc > 0.08
    if good.sum() < 60:
        good = np.ones(n, bool)

    m = good.astype(float)
    den = np.maximum(gaussian_filter1d(m, 22.0, mode="nearest"), 1e-4)
    baseA = gaussian_filter1d(cA * m, 22.0, mode="nearest") / den
    baseB = gaussian_filter1d(cB * m, 22.0, mode="nearest") / den
    hA = (cA - baseA) * good
    hB = (cB - baseB) * good

    scA = max(_mad(hA[good]), 1e-4)
    scB = max(_mad(hB[good]), 1e-4)
    hAc = np.clip(hA, -5.0 * scA, 5.0 * scA)
    hBc = np.clip(hB, -5.0 * scB, 5.0 * scB)

    candidates = []

    # 1. Ordinary telluric-corrected high-pass correlation.
    mask = good & (np.abs(hA) < 6.0 * scA) & (np.abs(hB) < 6.0 * scB)
    if mask.sum() < 120:
        mask = good
    Ls, c1 = _corr_fft(hAc, hBc, mask)
    candidates.extend(_peaks(Ls, c1, k=3, sep=2.0))

    # 2. Suppress absorption common to both nights at the same pixel:
    #    this is stationary residual telluric/artefact structure, not the star.
    abA = np.maximum(-hAc, 0.0)
    abB = np.maximum(-hBc, 0.0)
    both = (abA > 1.1 * scA) & (abB > 1.1 * scB) & mask
    common = np.minimum(abA, abB) * both
    hA2 = hAc + common
    hB2 = hBc + common
    _, c2 = _corr_fft(hA2, hB2, mask)
    candidates.extend(_peaks(Ls, c2, k=2, sep=2.0))

    # 3. Derivative correlation, insensitive to additive continuum steps.
    gA = np.gradient(hA2) * good
    gB = np.gradient(hB2) * good
    sg = max(_mad(np.r_[gA[good], gB[good]]), 1e-4)
    gA = np.clip(gA, -4.0 * sg, 4.0 * sg)
    gB = np.clip(gB, -4.0 * sg, 4.0 * sg)
    _, c3 = _corr_fft(gA, gB, mask)
    candidates.extend(_peaks(Ls, c3, k=1, sep=2.0))

    # 4. Votes from paired stellar line centres (after common suppression).
    pa, da = _line_centres(-hA2 * good, good, maxn=26)
    pb, db = _line_centres(-hB2 * good, good, maxn=26)
    if len(pa) and len(pb):
        nb = 361
        votes = np.zeros(nb, float)
        for i in range(len(pa)):
            for j in range(len(pb)):
                lag = pb[j] - pa[i]
                if -90.0 <= lag <= 90.0:
                    k = int(round((lag + 90.0) * 2.0))
                    if 0 <= k < nb:
                        votes[k] += min(da[i], db[j])
        votes = gaussian_filter1d(votes, 0.8, mode="nearest")
        Lv = -90.0 + 0.5 * np.arange(nb)
        candidates.extend(_peaks(Lv, votes, k=2, sep=2.0))

    uniq = []
    for v in candidates:
        if not np.isfinite(v) or v < -90.0 or v > 90.0:
            continue
        if all(abs(v - q) >= 1.8 for q in uniq):
            uniq.append(float(v))
    if not uniq:
        uniq = [0.0]
    candidates = uniq[:5]

    Xb = np.polynomial.chebyshev.chebvander(2.0 * x / max(n - 1, 1) - 1.0, 7)

    def fit_direction(template, target, Tind, TrawT, v0):
        spl = CubicSpline(x, template)
        dspl = spl.derivative()
        v = float(v0)
        rob = np.ones(n, float)
        last = None

        for it in range(7):
            pos = x - v
            pc = np.clip(pos, 0.0, n - 1.0)
            edge = (pos >= 1.8) & (pos <= n - 2.8)
            Tsrc = np.interp(pos, x, Tind)
            valid = edge & (Tind > 0.07) & (Tsrc > 0.07)
            if valid.sum() < 420:
                valid = edge & (Tind > 0.02) & (Tsrc > 0.02)
            if valid.sum() < 260:
                valid = edge

            ash = spl(pc)
            g = -dspl(pc)
            tsh = np.interp(pos, x, t)
            d = target - ash
            Asrc = np.exp(np.clip(ash, -6.0, 2.5))
            wph = (Asrc * TrawT) / (Asrc + TrawT + 1e-6)
            wph = np.maximum(wph, 1e-7)

            M = np.column_stack((Xb, t, tsh, g))
            w = wph * valid * rob
            sol = _wls(M, d, w)
            if not np.isfinite(sol).all():
                break
            dv = float(np.clip(sol[-1], -1.5, 1.5))
            resid = d - M @ sol
            z = resid * np.sqrt(wph * valid)
            sel = valid & (Tind > 0.22) & (Tsrc > 0.22)
            if sel.sum() < 40:
                sel = valid
            scl = _mad(z[sel]) if sel.sum() else 1e-4
            rob = _tukey(z / max(scl, 1e-6), 4.5)
            v += dv
            last = (resid, valid, wph, Tsrc)
            if abs(dv) < 2e-5 and it >= 3:
                break

        # final fixed-velocity nuisance refits
        resid = np.zeros(n)
        valid = np.ones(n, bool)
        wph = np.ones(n)
        Tsrc = np.ones(n)
        for _ in range(2):
            pos = x - v
            pc = np.clip(pos, 0.0, n - 1.0)
            edge = (pos >= 1.8) & (pos <= n - 2.8)
            Tsrc = np.interp(pos, x, Tind)
            valid = edge & (Tind > 0.07) & (Tsrc > 0.07)
            if valid.sum() < 420:
                valid = edge & (Tind > 0.02) & (Tsrc > 0.02)
            if valid.sum() < 260:
                valid = edge
            ash = spl(pc)
            tsh = np.interp(pos, x, t)
            d = target - ash
            Asrc = np.exp(np.clip(ash, -6.0, 2.5))
            wph = np.maximum((Asrc * TrawT) / (Asrc + TrawT + 1e-6), 1e-7)
            M0 = np.column_stack((Xb, t, tsh))
            w = wph * valid * rob
            sol = _wls(M0, d, w)
            if not np.isfinite(sol).all():
                break
            resid = d - M0 @ sol
            z = resid * np.sqrt(wph * valid)
            sel = valid & (Tind > 0.22) & (Tsrc > 0.22)
            if sel.sum() < 40:
                sel = valid
            scl = _mad(z[sel]) if sel.sum() else 1e-4
            rob = _tukey(z / max(scl, 1e-6), 4.0)

        z = resid * np.sqrt(wph * valid)
        sel = valid & (Tind > 0.22) & (Tsrc > 0.22)
        if sel.sum() < 40:
            sel = valid
        scl = _mad(z[sel]) if sel.sum() else 1e-4
        return {
            "v": float(v), "r": resid, "valid": valid, "wph": wph,
            "scale": float(max(scl, 1e-7))
        }

    fits = [fit_direction(yA, yB, Tc, Braw, v0) for v0 in candidates]
    medscale = float(np.median([f["scale"] for f in fits]))
    common = max(medscale, 1e-7)

    emphasis = 1.0 + 1.3 * np.clip(-hB, 0.0, 2.0)

    best_i = 0
    best_score = np.inf
    kap = 2.5
    for i, f in enumerate(fits):
        valid = f["valid"]
        if valid.sum() < 60:
            continue
        z = np.abs(f["r"] * np.sqrt(np.maximum(f["wph"] * valid, 0.0))) / common
        rho = np.where(z <= kap, 0.5 * z * z, kap * (z - 0.5 * kap))
        ww = emphasis * valid
        den = float(ww.sum())
        if den < 1e-9:
            continue
        score = float((ww * rho).sum() / den)
        score += 0.02 * (1.0 - float(valid.mean()))
        if score < best_score:
            best_score = score
            best_i = i

    vbest = fits[best_i]["v"]

    # Forward-backward average removes one-sided template-noise bias.
    rev = fit_direction(yB, yA, Tc, Araw, -vbest)
    vback = -rev["v"]
    if np.isfinite(vback) and abs(vback - vbest) < 2.5:
        vbest = 0.5 * (vbest + vback)

    return float(vbest * STEP)
