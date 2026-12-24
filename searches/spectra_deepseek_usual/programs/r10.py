import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

STEP = 800.0
LS = np.arange(-90, 91)


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    return float(1.4826 * np.median(np.abs(x - np.median(x))) + 1e-9)


def wls(M, y, w):
    w = np.maximum(np.asarray(w, float), 0.0)
    if w.sum() < 1e-12:
        return np.zeros(M.shape[1])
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


def local_smooth(y, mask, sigma):
    m = mask.astype(float)
    den = gaussian_filter1d(m, sigma, mode="nearest")
    num = gaussian_filter1d(y * m, sigma, mode="nearest")
    return num / np.maximum(den, 1e-4)


def telluric_alpha(y, t, Tc):
    m = Tc > 0.965
    if m.sum() < 60:
        return 1.0
    base = local_smooth(y, m, 26.0)
    deep = (Tc < 0.90) & (Tc > 0.03) & (t < -0.03)
    if deep.sum() < 6:
        return 1.0
    q = (y[deep] - base[deep]) / t[deep]
    q = q[np.isfinite(q) & (q > 0.25) & (q < 2.2)]
    if q.size < 5:
        return 1.0
    return float(np.clip(np.median(q), 0.45, 1.7))


def detect_artefacts(y, Tc):
    bad = np.zeros(len(y), bool)
    d = np.diff(y)
    sc = mad(d[Tc > 0.25] if (Tc > 0.25).sum() > 80 else d)
    thr = max(8.0 * sc, 0.28)
    idx = np.flatnonzero(np.abs(d) > thr)
    for i in idx:
        bad[max(0, i - 2):min(len(y), i + 4)] = True
    return bad


def tukey(z, c=4.5):
    u = np.abs(z) / c
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n < 128:
        return 0.0

    x = np.arange(n, dtype=float)
    Tc = np.clip(np.nan_to_num(T, nan=1.0), 0.02, 1.0)
    t = np.log(Tc)
    Araw = np.maximum(np.nan_to_num(A, nan=0.01), 0.008)
    Braw = np.maximum(np.nan_to_num(B, nan=0.01), 0.008)
    yA = np.clip(np.log(Araw), -6.0, 3.0)
    yB = np.clip(np.log(Braw), -6.0, 3.0)

    # Remove estimated telluric depth separately on each night.
    aA = telluric_alpha(yA, t, Tc)
    aB = telluric_alpha(yB, t, Tc)
    uA = np.clip(yA - aA * t, -6.0, 3.0)
    uB = np.clip(yB - aB * t, -6.0, 3.0)

    badA = detect_artefacts(uA, Tc)
    badB = detect_artefacts(uB, Tc)

    # Repair only masked join positions for the interpolated template.
    uAclean = uA.copy()
    if badA.any() and (~badA).sum() > 20:
        uAclean[badA] = np.interp(x[badA], x[~badA], uA[~badA])

    rel = np.clip((Tc - 0.035) / 0.965, 0.0, 1.0) ** 1.5
    goodA = (~badA) & (rel > 0.02)
    goodB = (~badB) & (rel > 0.02)
    if goodA.sum() < 120:
        goodA = ~badA
        relA = np.where(badA, 0.0, 1.0)
    else:
        relA = rel * (~badA)
    if goodB.sum() < 120:
        goodB = ~badB
        relB = np.where(badB, 0.0, 1.0)
    else:
        relB = rel * (~badB)

    # Local continuum subtraction and robust amplitude normalisation.
    baseA = local_smooth(uAclean, goodA, 28.0)
    baseB = local_smooth(uB, goodB, 28.0)
    hA = (uAclean - baseA) * goodA
    hB = (uB - baseB) * goodB

    sA = max(mad(hA[goodA]), 1e-4)
    sB = max(mad(hB[goodB]), 1e-4)
    ha = np.where(goodA, np.clip(hA / sA, -5.0, 5.0), 0.0)
    hb = np.where(goodB, np.clip(hB / sB, -5.0, 5.0), 0.0)

    # Exhaustive robust integer-lag registration.
    scores = np.full(len(LS), np.inf)
    for j, L0 in enumerate(LS):
        L = int(L0)
        if L >= 0:
            aa = ha[0:n - L]
            bb = hb[L:n]
            ww = relA[0:n - L] * relB[L:n]
        else:
            k = -L
            aa = ha[k:n]
            bb = hb[0:n - k]
            ww = relA[k:n] * relB[0:n - k]
        sw = float(ww.sum())
        if sw < 30.0:
            continue

        saa = float((ww * aa * aa).sum())
        if saa < 1e-8:
            continue
        c = float((ww * aa * bb).sum() / saa)
        c = float(np.clip(c, 0.35, 2.8))
        rr = bb - c * aa
        norm = np.sqrt(1.0 + c * c)
        z = np.abs(rr) / max(norm, 0.5)
        delta = 2.2
        rho = np.where(z <= delta, 0.5 * z * z, delta * (z - 0.5 * delta))

        # Keep unmatched strong features influential, including sparse windows.
        emph = 1.0 + 2.2 * np.minimum(np.abs(aa) + np.abs(bb), 5.0) / 5.0
        ww2 = ww * emph
        den = float(ww2.sum())
        if den > 1e-8:
            scores[j] = float((ww2 * rho).sum() / den)

    if not np.isfinite(scores).any():
        return 0.0

    # Let strong unmatched features matter more than continuum noise.
    loc = []
    for i in range(1, len(scores) - 1):
        if np.isfinite(scores[i]) and scores[i] <= scores[i - 1] and scores[i] <= scores[i + 1]:
            loc.append(i)
    if not loc:
        loc = [int(np.nanargmin(scores))]
    loc.sort(key=lambda i: scores[i])

    candidates = []
    for i in loc:
        L0 = float(LS[i])
        den = scores[i - 1] - 2.0 * scores[i] + scores[i + 1] if 0 < i < len(scores) - 1 else -1.0
        if np.isfinite(den) and den > 1e-12:
            sh = 0.5 * (scores[i - 1] - scores[i + 1]) / den
            L0 += float(np.clip(sh, -0.65, 0.65))
        if all(abs(L0 - q) >= 2.0 for q in candidates):
            candidates.append(float(L0))
        if len(candidates) >= 5:
            break

    # Refine each candidate with a log-flux template and smooth continuum.
    X = np.polynomial.chebyshev.chebvander(2.0 * x / max(n - 1.0, 1.0) - 1.0, 5)
    spl = CubicSpline(x, uAclean)
    dspl = spl.derivative()

    def refine(v0):
        v = float(np.clip(v0, -89.0, 89.0))
        rob = np.ones(n, float)
        final_r = np.zeros(n)
        final_w = np.zeros(n)
        final_valid = np.zeros(n, bool)
        final_scale = 1e-4

        for it in range(7):
            pos = x - v
            pc = np.clip(pos, 0.0, n - 1.0)
            edge = (pos >= 2.0) & (pos <= n - 3.0)
            src = np.interp(pos, x, relA)
            valid = edge & (src > 0.012) & (relB > 0.012)
            if valid.sum() < 120:
                valid = edge & (relB > 0.012)
            if valid.sum() < 80:
                valid = edge

            ash = spl(pc)
            D = -dspl(pc)
            Asrc = np.exp(np.clip(ash, -5.5, 2.2))
            wph = (Asrc * Braw) / (Asrc + Braw + 1e-6)
            wb = np.maximum(wph, 1e-7) * valid * src * relB
            w = wb * rob
            if w.sum() < 1e-9:
                break

            d = uB - ash
            M = np.column_stack((X, D))
            sol = wls(M, d, w)
            if not np.isfinite(sol).all():
                break
            dv = float(np.clip(sol[-1], -1.4, 1.4))
            resid = d - M @ sol
            z = resid * np.sqrt(np.maximum(wb, 0.0))
            sel = valid & (src > 0.15) & (relB > 0.15)
            if sel.sum() < 70:
                sel = valid
            scl = mad(z[sel]) if sel.sum() else 1e-4
            rob = tukey(z / max(scl, 1e-6), 4.5)
            v = float(np.clip(v + dv, -89.0, 89.0))
            if it >= 3 and abs(dv) < 2e-5:
                break

        # Fixed-velocity robust continuum refits.
        for _ in range(2):
            pos = x - v
            pc = np.clip(pos, 0.0, n - 1.0)
            edge = (pos >= 2.0) & (pos <= n - 3.0)
            src = np.interp(pos, x, relA)
            valid = edge & (src > 0.012) & (relB > 0.012)
            if valid.sum() < 120:
                valid = edge & (relB > 0.012)
            if valid.sum() < 80:
                valid = edge
            ash = spl(pc)
            Asrc = np.exp(np.clip(ash, -5.5, 2.2))
            wph = (Asrc * Braw) / (Asrc + Braw + 1e-6)
            wb = np.maximum(wph, 1e-7) * valid * src * relB
            w = wb * rob
            if w.sum() < 1e-9:
                break
            d = uB - ash
            c = wls(X, d, w)
            if not np.isfinite(c).all():
                break
            resid = d - X @ c
            z = resid * np.sqrt(np.maximum(wb, 0.0))
            sel = valid & (src > 0.15) & (relB > 0.15)
            if sel.sum() < 70:
                sel = valid
            scl = mad(z[sel]) if sel.sum() else 1e-4
            rob = tukey(z / max(scl, 1e-6), 4.2)
            final_r, final_w, final_valid, final_scale = resid, wb, valid, max(scl, 1e-7)

        return {
            "v": float(v), "r": final_r, "w": final_w,
            "valid": final_valid, "scale": float(final_scale)
        }

    fits = [refine(v0) for v0 in candidates]
    common = max(float(np.median([f["scale"] for f in fits])), 1e-7)

    # Emphasise absorption in the target night so sparse line mismatches remain visible.
    absB = np.clip(-hB / sB, 0.0, 2.5)
    emphB = 1.0 + 3.0 * absB

    best_v = fits[0]["v"]
    best_score = np.inf
    delta = 2.5
    for f in fits:
        valid = f["valid"]
        if valid.sum() < 70:
            continue
        z = np.abs(f["r"] * np.sqrt(np.maximum(f["w"], 0.0))) / common
        rho = np.where(z <= delta, 0.5 * z * z, delta * (z - 0.5 * delta))
        ww = f["w"] * emphB * valid
        den = float(ww.sum())
        if den < 1e-9:
            continue
        sc = float((ww * rho).sum() / den)
        sc += 0.006 * (1.0 - float(valid.mean()))
        if sc < best_score:
            best_score = sc
            best_v = f["v"]

    return float(np.clip(best_v, -90.0, 90.0) * STEP)
