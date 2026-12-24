import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

STEP = 800.0


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    return float(1.4826 * np.median(np.abs(x - np.median(x))) + 1e-9)


def tukey(z, c=4.5):
    u = np.abs(z) / c
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def wls(M, y, w):
    w = np.maximum(np.asarray(w, float), 0.0)
    if w.sum() < 1e-12:
        return np.zeros(M.shape[1])
    sw = np.sqrt(w)
    Mw = M * sw[:, None]
    yw = y * sw
    H = Mw.T @ Mw
    b = Mw.T @ yw
    d = np.diag(H).copy()
    H[np.diag_indices_from(H)] += 1e-9 * (np.max(d) + 1e-12)
    try:
        return np.linalg.solve(H, b)
    except Exception:
        return np.linalg.lstsq(Mw, yw, rcond=None)[0]


def repair_common_joins(yA, yB, T):
    n = len(yA)
    w = 10
    if n < 4 * w:
        return yA, yB
    ca = np.r_[0.0, np.cumsum(yA)]
    cb = np.r_[0.0, np.cumsum(yB)]
    idx = np.arange(w, n - w)
    jA = (ca[idx + w] - ca[idx] - ca[idx] + ca[idx - w]) / w
    jB = (cb[idx + w] - cb[idx] - cb[idx] + cb[idx - w]) / w
    tg = np.convolve((T > 0.95).astype(float), np.ones(2 * w + 1), "same")
    ok = tg[idx] >= 2 * w - 1
    if ok.sum() < 20:
        return yA, yB
    sc = mad(np.r_[jA[ok], jB[ok]])
    thr = max(6.0 * sc, 0.11)
    hit = ok & (np.abs(jA) > thr) & (np.abs(jB) > thr) & (jA * jB > 0.0)
    if not hit.any():
        return yA, yB
    positions = idx[hit]
    strength = np.minimum(np.abs(jA[hit]), np.abs(jB[hit]))
    groups = []
    cur = [0]
    for k in range(1, len(positions)):
        if positions[k] - positions[cur[-1]] <= 3:
            cur.append(k)
        else:
            groups.append(cur)
            cur = [k]
    groups.append(cur)
    bounds = []
    for g in groups:
        j = g[int(np.argmax(strength[g]))]
        bounds.append((int(positions[j]), float(jA[np.where(idx == positions[j])[0][0]]),
                       float(jB[np.where(idx == positions[j])[0][0]])))
    if len(bounds) > 8:
        bounds = sorted(bounds, key=lambda z: -min(abs(z[1]), abs(z[2])))[:8]
    ya = yA.copy()
    yb = yB.copy()
    for i, ja, jb in sorted(bounds):
        ya[i:] -= ja
        yb[i:] -= jb
    return ya, yb


def telluric_depth(y, t, T):
    good = T > 0.965
    if good.sum() < 80:
        return 1.0
    m = good.astype(float)
    den = np.maximum(gaussian_filter1d(m, 24.0, mode="nearest"), 1e-4)
    base = gaussian_filter1d(y * m, 24.0, mode="nearest") / den
    deep = (T < 0.90) & (T > 0.03) & (t < -0.02)
    if deep.sum() < 6:
        return 1.0
    q = (y[deep] - base[deep]) / t[deep]
    q = q[np.isfinite(q) & (q > -0.5) & (q < 3.0)]
    if q.size < 5:
        return 1.0
    return float(np.clip(np.median(q), 0.35, 1.8))


def highpass(u, T, sigma=22.0):
    good = T > 0.16
    if good.sum() < 100:
        good = T > 0.04
    if good.sum() < 60:
        good = np.ones_like(T, bool)
    m = good.astype(float)
    den = np.maximum(gaussian_filter1d(m, sigma, mode="nearest"), 1e-4)
    base = gaussian_filter1d(u * m, sigma, mode="nearest") / den
    return (u - base) * m


def weighted_corr(a, b, w, zero_mean=True):
    sw = float(w.sum())
    if sw < 1e-8:
        return -2.0
    if zero_mean:
        ma = float((w * a).sum() / sw)
        mb = float((w * b).sum() / sw)
        aa = a - ma
        bb = b - mb
    else:
        aa = a
        bb = b
    va = float((w * aa * aa).sum())
    vb = float((w * bb * bb).sum())
    if va < 1e-16 or vb < 1e-16:
        return -2.0
    return float((w * aa * bb).sum() / np.sqrt(va * vb))


def scan_lags(a, b, w, zero_mean=True):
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
        out[j] = weighted_corr(aa, bb, ww, zero_mean)
    return Ls, out


def peaks(Ls, c, k=3, sep=2.0):
    c = np.nan_to_num(np.asarray(c, float), nan=-2.0)
    if len(c) < 3:
        return []
    loc = [i for i in range(1, len(c) - 1)
           if c[i] >= c[i - 1] and c[i] > c[i + 1]]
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


def absorption_centres(pa, mask, maxn=28):
    sm = gaussian_filter1d(np.maximum(pa, 0.0), 0.8, mode="nearest")
    vals = sm[mask]
    if vals.size < 20:
        return np.array([]), np.array([])
    thr = max(2.4 * mad(vals), 0.012)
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
    if n < 64:
        return 0.0

    x = np.arange(n, dtype=float)
    Tc = np.clip(np.nan_to_num(T, nan=1.0), 0.02, 1.0)
    Araw = np.maximum(np.nan_to_num(A, nan=0.01), 0.008)
    Braw = np.maximum(np.nan_to_num(B, nan=0.01), 0.008)
    yA = np.clip(np.log(Araw), -6.0, 3.0)
    yB = np.clip(np.log(Braw), -6.0, 3.0)

    yA, yB = repair_common_joins(yA, yB, Tc)

    t = np.log(Tc)
    aA = telluric_depth(yA, t, Tc)
    aB = telluric_depth(yB, t, Tc)
    uA = np.clip(yA - aA * t, -6.0, 3.0)
    uB = np.clip(yB - aB * t, -6.0, 3.0)

    rel = 0.10 + 0.90 * Tc * Tc
    good = Tc > 0.14
    if good.sum() < 100:
        good = Tc > 0.03
    if good.sum() < 60:
        good = np.ones(n, bool)

    hA = highpass(uA, Tc)
    hB = highpass(uB, Tc)
    scA = max(mad(hA[good]), 1e-4)
    scB = max(mad(hB[good]), 1e-4)

    # Positive absorption channels: isolated stellar lines dominate, noise does not cancel.
    pa = np.clip(-hA, 0.0, 5.0 * scA)
    pb = np.clip(-hB, 0.0, 5.0 * scB)
    ha = np.clip(hA, -4.5 * scA, 4.5 * scA)
    hb = np.clip(hB, -4.5 * scB, 4.5 * scB)
    wsearch = rel * good

    Ls, prof_pos = scan_lags(pa, pb, wsearch, zero_mean=False)
    _, prof_cor = scan_lags(ha, hb, wsearch, zero_mean=True)

    candidates = []
    candidates.extend(peaks(Ls, prof_pos, k=3, sep=2.0))
    candidates.extend(peaks(Ls, prof_cor, k=2, sep=2.0))

    # Ordered line-centre translation votes, restricted to clean telluric pixels.
    mline = good & (Tc > 0.30)
    if mline.sum() < 60:
        mline = good
    ca_pos, ca_dep = absorption_centres(pa, mline, maxn=26)
    cb_pos, cb_dep = absorption_centres(pb, mline, maxn=26)
    if len(ca_pos) and len(cb_pos):
        Lv = np.arange(-90.0, 90.01, 0.5)
        votes = np.zeros(len(Lv), float)
        for i in range(len(ca_pos)):
            for j in range(len(cb_pos)):
                lag = cb_pos[j] - ca_pos[i]
                if -90.0 <= lag <= 90.0:
                    rr = np.log((ca_dep[i] + 0.02) / (cb_dep[j] + 0.02))
                    ww = min(ca_dep[i], cb_dep[j], 1.2) * (
                        0.35 + 0.65 * np.exp(-0.5 * (rr / 0.8) ** 2)
                    )
                    kk = int(round((lag + 90.0) * 2.0))
                    if 0 <= kk < len(votes):
                        votes[kk] += ww
        votes = gaussian_filter1d(votes, 0.8, mode="nearest")
        candidates.extend(peaks(Lv, votes, k=2, sep=2.0))

    candidates.append(0.0)
    uniq = []
    for v in candidates:
        if not np.isfinite(v) or v < -89.0 or v > 89.0:
            continue
        if all(abs(v - q) >= 1.8 for q in uniq):
            uniq.append(float(v))
    if not uniq:
        return 0.0
    candidates = uniq[:6]

    X = np.polynomial.chebyshev.chebvander(2.0 * x / max(n - 1.0, 1.0) - 1.0, 3)

    def fit_direction(template, target, traw, bw, hTem, hTar, v0):
        spl = CubicSpline(x, template)
        dspl = spl.derivative()
        v = float(np.clip(v0, -88.0, 88.0))
        rob = np.ones(n, float)
        final_res = np.zeros(n)
        final_wb = np.zeros(n)
        final_valid = np.ones(n, bool)

        for it in range(7):
            pos = x - v
            pc = np.clip(pos, 0.0, n - 1.0)
            edge = (pos >= 2.0) & (pos <= n - 3.0)
            tsrc = np.interp(pos, x, Tc)
            valid = edge & (Tc > 0.025) & (tsrc > 0.025)
            if valid.sum() < 80:
                valid = edge
            relsrc = np.interp(pos, x, rel)
            ash = spl(pc)
            D = -dspl(pc)
            Asrc = np.interp(pos, x, traw)
            wph = np.maximum((Asrc * bw) / (Asrc + bw + 1e-6), 1e-7)
            wb = wph * rel * relsrc * valid
            w = wb * rob
            if w.sum() < 1e-10:
                break

            d = target - ash
            M = np.column_stack((X, D))
            sol = wls(M, d, w)
            if not np.isfinite(sol).all():
                break
            dv_raw = float(sol[-1])
            dv = float(np.clip(dv_raw, -2.0, 2.0))
            resid = d - (X @ sol[:-1] + D * dv)
            z = resid * np.sqrt(np.maximum(wb, 0.0))
            sel = valid & (rel > 0.30) & (relsrc > 0.30)
            if sel.sum() < 50:
                sel = valid
            scl = mad(z[sel]) if sel.sum() else 1e-4
            rob = tukey(z / max(scl, 1e-6), 4.5)
            v = float(np.clip(v + dv, -88.0, 88.0))
            if it >= 3 and abs(dv) < 2e-5:
                break

        # Fixed-lag robust nuisance refits.
        for _ in range(2):
            pos = x - v
            pc = np.clip(pos, 0.0, n - 1.0)
            edge = (pos >= 2.0) & (pos <= n - 3.0)
            tsrc = np.interp(pos, x, Tc)
            valid = edge & (Tc > 0.025) & (tsrc > 0.025)
            if valid.sum() < 80:
                valid = edge
            relsrc = np.interp(pos, x, rel)
            ash = spl(pc)
            Asrc = np.interp(pos, x, traw)
            wph = np.maximum((Asrc * bw) / (Asrc + bw + 1e-6), 1e-7)
            wb = wph * rel * relsrc * valid
            w = wb * rob
            if w.sum() < 1e-10:
                break
            d = target - ash
            c = wls(X, d, w)
            if not np.isfinite(c).all():
                break
            resid = d - X @ c
            z = resid * np.sqrt(np.maximum(wb, 0.0))
            sel = valid & (rel > 0.30) & (relsrc > 0.30)
            if sel.sum() < 50:
                sel = valid
            scl = mad(z[sel]) if sel.sum() else 1e-4
            rob = tukey(z / max(scl, 1e-6), 4.0)
            final_res, final_wb, final_valid = resid, wb, valid

        pos = x - v
        pc = np.clip(pos, 0.0, n - 1.0)
        edge = (pos >= 2.0) & (pos <= n - 3.0)
        tsrc = np.interp(pos, x, Tc)
        valid = edge & (Tc > 0.025) & (tsrc > 0.025)
        if valid.sum() < 80:
            valid = edge
        relsrc = np.interp(pos, x, rel)
        ash = spl(pc)
        Asrc = np.interp(pos, x, traw)
        wph = np.maximum((Asrc * bw) / (Asrc + bw + 1e-6), 1e-7)
        wb = wph * rel * relsrc * valid
        d = target - ash
        c = wls(X, d, wb * rob)
        if np.isfinite(c).all():
            resid = d - X @ c
            z = resid * np.sqrt(np.maximum(wb, 0.0))
            sel = valid & (rel > 0.30) & (relsrc > 0.30)
            if sel.sum() < 50:
                sel = valid
            scl = mad(z[sel]) if sel.sum() else 1e-4
        else:
            resid = d
            scl = 1e-3
        hApos = np.interp(pos, x, hTem)
        return {
            "v": float(v),
            "r": resid,
            "wb": wb,
            "valid": valid,
            "pos": pos,
            "hA": hApos,
            "hB": hTar,
            "sigma": float(max(scl, 1e-7)),
        }

    fits = [fit_direction(uA, uB, Araw, Braw, hA, hB, v0) for v0 in candidates]
    sig_med = max(float(np.median([f["sigma"] for f in fits])), 1e-7)

    best = fits[0]
    best_score = np.inf
    for f in fits:
        valid = f["valid"]
        if valid.sum() < 60:
            continue
        zz = np.abs(f["r"]) * np.sqrt(np.maximum(f["wb"], 0.0)) / sig_med
        # Cauchy loss: bounded influence for artefacts, but genuine line
        # mismatches never disappear completely as in a hard clip.
        rho = np.log1p((zz / 2.5) ** 2)
        absB = np.clip(-f["hB"], 0.0, 0.8)
        absA = np.clip(-f["hA"], 0.0, 0.8)
        emph = 1.0 + 10.0 * (absB + absA)
        ww = f["wb"] * emph
        den = float(ww.sum())
        if den < 1e-10:
            continue
        score = float((ww * rho).sum() / den)
        score += 0.01 * (1.0 - float(valid.mean()))
        if score < best_score:
            best_score = score
            best = f

    vbest = best["v"]

    # Forward-backward symmetric refinement reduces edge/template-noise bias.
    rev = fit_direction(uB, uA, Braw, Araw, hB, hA, -vbest)
    vback = -rev["v"]
    if (np.isfinite(vback) and abs(vback - vbest) < 1.5 and
            rev["sigma"] < 3.0 * max(best["sigma"], 1e-6)):
        vbest = 0.5 * (vbest + vback)

    return float(np.clip(vbest, -90.0, 90.0) * STEP)
