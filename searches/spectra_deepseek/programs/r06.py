import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
from scipy.interpolate import CubicSpline

STEP = 800.0
MAXL = 88
MARGIN = 93


def prepare(S):
    S = np.asarray(S, dtype=float)
    P = np.clip(S, 0.02, None)
    L = np.log(P)
    base = percentile_filter(L, 95, size=201, mode="nearest")
    base = gaussian_filter1d(base, 60.0, mode="nearest")
    q = np.clip(base - L, -0.25, 3.0)
    q = gaussian_filter1d(q, 0.4, mode="nearest")
    d2 = q[2:] - 2.0 * q[1:-1] + q[:-2]
    wt = np.sqrt(np.clip(S[1:-1], 0.05, 4.0))
    sg = np.median(np.abs(d2 * wt)) / (0.67448975 * np.sqrt(6.0))
    sg = max(float(sg), 0.0012)
    return q, S, sg


def make_mask(T):
    for th in (0.985, 0.97, 0.95, 0.90, 0.80, 0.55, 0.0):
        ok = T >= th
        if ok.mean() >= 0.62:
            return ok.astype(float)
    return np.ones(len(T), dtype=float)


def atmosphere(T):
    Tc = np.clip(np.asarray(T, dtype=float), 0.03, 1.0)
    e = np.clip(-np.log(Tc), 0.0, 3.5)
    return gaussian_filter1d(e, 0.3, mode="nearest")


def lin_solve(H, g):
    k = H.shape[0]
    tr = max(float(np.trace(H)) / max(k, 1), 1e-14)
    A = H + 1e-9 * tr * np.eye(k)
    try:
        return np.linalg.solve(A, g)
    except Exception:
        return np.linalg.lstsq(A, g, rcond=None)[0]


def coarse_signal(q, S, sg, e, z):
    n = len(q)
    X = np.column_stack((np.ones(n), z, z * z, z * z * z, e, z * e))
    bw = np.clip(S, 0.05, 4.0)
    rw = np.ones(n)
    coef = np.zeros(6)
    res = q.copy()
    for _ in range(3):
        sw = np.sqrt(bw * rw)
        Xw = X * sw[:, None]
        coef = lin_solve(Xw.T @ Xw, Xw.T @ (q * sw))
        res = q - X @ coef
        r = res * np.sqrt(bw) / sg
        rw = 1.0 / (1.0 + (r / 4.0) ** 2)
    return np.clip(res, -0.4, 2.2)


def corr_profile(qA, mA, B1, B2, mB, a0, L):
    n = len(qA)
    taper = np.hanning(L) ** 0.25
    wA = mA[a0:a0 + L] * taper
    a = qA[a0:a0 + L]
    wa = wA * a
    wa2 = wA * a * a

    W = np.correlate(mB, wA, mode="valid")
    SA = np.correlate(mB, wa, mode="valid")
    SA2 = np.correlate(mB, wa2, mode="valid")
    SB = np.correlate(B1, wA, mode="valid")
    SB2 = np.correlate(B2, wA, mode="valid")
    SAB = np.correlate(B1, wa, mode="valid")

    wsafe = np.maximum(W, 1e-9)
    num = SAB - SA * SB / wsafe
    denA = np.maximum(SA2 - SA * SA / wsafe, 0.0)
    denB = np.maximum(SB2 - SB * SB / wsafe, 0.0)
    den = np.sqrt(np.maximum(denA * denB, 1e-18))
    corr = np.where((W > 1e-5) & (den > 1e-10), num / np.maximum(den, 1e-12), -1.0)
    return corr, W, float(np.sum(wA))


def find_peaks(vals, lags, topn=4, minv=-1.0, sep=4):
    cand = []
    m = len(vals)
    for i in range(1, m - 1):
        if vals[i] >= vals[i - 1] and vals[i] >= vals[i + 1] and vals[i] > minv:
            cand.append(i)
    cand.sort(key=lambda i: vals[i], reverse=True)
    out = []
    for i in cand:
        if all(abs(lags[i] - lags[j]) > sep for j, _ in out):
            out.append((i, float(vals[i])))
            if len(out) >= topn:
                break
    if not out:
        i = int(np.argmax(vals))
        out = [(i, float(vals[i]))]
    return out


def sub_lag(vals, i, lags):
    off = 0.0
    if 0 < i < len(vals) - 1:
        d = vals[i - 1] - 2.0 * vals[i] + vals[i + 1]
        if d < -1e-12:
            off = 0.5 * (vals[i - 1] - vals[i + 1]) / d
            off = float(np.clip(off, -0.85, 0.85))
    return float(lags[i]) + off


def cluster_candidates(votes):
    if not votes:
        return []
    grid = np.arange(-MAXL, MAXL + 1e-9, 0.25)
    dens = np.zeros(len(grid))
    for lag, wt in votes:
        dens += wt * np.exp(-0.5 * ((grid - lag) / 1.6) ** 2)
    idx = []
    for i in range(1, len(grid) - 1):
        if dens[i] >= dens[i - 1] and dens[i] > dens[i + 1]:
            idx.append(i)
    if not idx:
        idx = [int(np.argmax(dens))]
    idx.sort(key=lambda i: dens[i], reverse=True)
    centers = []
    for i in idx:
        c = float(grid[i])
        if all(abs(c - d) > 5.0 for d in centers):
            centers.append(c)
            if len(centers) >= 3:
                break
    maxd = max(float(dens.max()), 1e-12)
    out = []
    for c in centers:
        ii = int(np.argmin(np.abs(grid - c)))
        if dens[ii] < 0.04 * maxd and out:
            continue
        near = [(lag, wt) for lag, wt in votes if abs(lag - c) <= 3.0]
        if near:
            sw = sum(w for _, w in near)
            s = sum(w * l for l, w in near) / max(sw, 1e-12)
        else:
            s = c
        out.append(float(s))
    return out


def estimate(A, B, T):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    T = np.clip(np.asarray(T, dtype=float), 0.0, 1.0)
    n = len(A)
    x = np.arange(n, dtype=float)
    z = (x - 0.5 * (n - 1)) / (0.5 * (n - 1))

    e = atmosphere(T)
    qA, SA, sgA = prepare(A)
    qB, SB, sgB = prepare(B)

    ca = coarse_signal(qA, SA, sgA, e, z)
    cb = coarse_signal(qB, SB, sgB, e, z)

    m = make_mask(T)
    B1 = m * cb
    B2 = B1 * cb
    lags = np.arange(-MAXL, MAXL + 1, dtype=int)

    # Global masked normalized correlation over the fixed central overlap.
    Lg = n - 2 * MAXL
    corrG, WG, _ = corr_profile(ca, m, B1, B2, m, MAXL, Lg)
    qvG = corrG
    gp = find_peaks(qvG, lags, topn=5, minv=-1.0, sep=4)

    # Detect line-dense spectra by their filling fraction.
    sel = m > 0.5
    if sel.sum() > 30:
        qsA = gaussian_filter1d(ca, 1.0, mode="nearest")
        qsB = gaussian_filter1d(cb, 1.0, mode="nearest")
        thA = max(0.035, 1.5 * sgA)
        thB = max(0.035, 1.5 * sgB)
        fAfill = float(np.mean(qsA[sel] > thA))
        fBfill = float(np.mean(qsB[sel] > thB))
        fill = 0.5 * (fAfill + fBfill)
    else:
        fill = 0.0

    if fill > 0.42:
        i = gp[0][0]
        s = sub_lag(qvG, i, lags)
        return float(np.clip(s, -MAXL, MAXL) * STEP)

    # Local block lag votes: each block contributes its strongest distinct peaks.
    votes = []
    starts_short = np.linspace(MAXL, n - 112 - MAXL, 7)
    starts_long = np.linspace(MAXL, n - 224 - MAXL, 4)

    for L, starts in ((112, starts_short), (224, starts_long)):
        taper = np.hanning(L) ** 0.25
        for a0f in starts:
            a0 = int(round(float(a0f)))
            if a0 < MAXL or a0 + L + MAXL > n:
                continue
            wloc = m[a0:a0 + L] * taper
            sw = float(np.sum(wloc))
            if sw < 5.0:
                continue
            aloc = ca[a0:a0 + L]
            mu = float(np.dot(wloc, aloc) / sw)
            varA = float(np.dot(wloc, (aloc - mu) ** 2) / sw)
            snr_amp = np.sqrt(max(varA, 0.0) / max(sgA * sgA, 1e-9))
            snr_fac = float(np.clip(snr_amp / 2.5, 0.25, 2.0))

            corr, Wout, sumw = corr_profile(ca, m, B1, B2, m, a0, L)
            qv = corr[a0 + lags]
            pklist = find_peaks(qv, lags, topn=2, minv=0.08, sep=5)
            for rank, (ii, pk) in enumerate(pklist):
                kk = a0 + int(lags[ii])
                if kk < 0 or kk >= len(Wout):
                    continue
                clean_frac = float(Wout[kk]) / max(sumw, 1e-9)
                if clean_frac < 0.18:
                    continue
                clean_fac = float(np.clip((clean_frac - 0.12) / 0.50, 0.0, 1.0))
                if clean_fac <= 0.0:
                    continue
                lag_est = sub_lag(qv, ii, lags)
                wt = (max(float(pk), 0.0) ** 2) * snr_fac * clean_fac
                if rank > 0:
                    wt *= 0.30
                if wt > 1e-5:
                    votes.append((lag_est, wt))

    cands = []
    for s in cluster_candidates(votes):
        if all(abs(s - c) > 2.0 for c in cands):
            cands.append(s)
        if len(cands) >= 3:
            break
    for ii, _ in gp[:4]:
        s = sub_lag(qvG, ii, lags)
        if all(abs(s - c) > 2.0 for c in cands):
            cands.append(s)
        if len(cands) >= 4:
            break
    if not cands:
        cands = [sub_lag(qvG, gp[0][0], lags)]

    # Symmetric robust template refinement on a fixed central comparison window.
    fA = CubicSpline(x, qA)
    fB = CubicSpline(x, qB)
    fE = CubicSpline(x, e)
    dA, dB, dE = fA.derivative(), fB.derivative(), fE.derivative()

    xc = np.arange(MARGIN, n - MARGIN, dtype=float)
    sl = slice(MARGIN, n - MARGIN)
    zc = (xc - 0.5 * (n - 1)) / (0.5 * (n - 1))
    one = np.ones_like(xc)
    zc2 = zc * zc
    zc3 = zc2 * zc
    e0 = e[sl]
    e0z = e0 * zc
    yB = qB[sl]
    yA = qA[sl]
    bwB = np.clip(SB[sl], 0.05, 4.0)
    bwA = np.clip(SA[sl], 0.05, 4.0)
    Nw = len(xc)
    wm0 = np.clip((T[sl] - 0.15) / 0.65, 0.08, 1.0)

    def block_eval(y, fval, dfv, e1, de1, bw, rw, wm, sign):
        sw = np.sqrt(np.maximum(bw * rw * wm, 1e-12))
        X = np.column_stack((one, zc, zc2, zc3, e0, e0z, e1, zc * e1))
        Xw = X * sw[:, None]
        H = Xw.T @ Xw
        yf = (y - fval) * sw
        coef = lin_solve(H, Xw.T @ yf)
        res = (y - fval) - X @ coef
        q1 = coef[6] + coef[7] * zc
        J = sign * (dfv + q1 * de1)
        Jw = J * sw
        hxd = Xw.T @ Jw
        hdd = float(Jw @ Jw)
        gd = float(Jw @ yf)
        Hinv_h = lin_solve(H, hxd)
        den = hdd - float(hxd @ Hinv_h)
        num = gd - float(hxd @ coef)
        return den, num, res

    def refine(s0):
        s = float(np.clip(s0, -MAXL, MAXL))
        rwB = np.ones(Nw)
        rwA = np.ones(Nw)
        for it in range(5):
            uf = xc - s
            ur = xc + s
            f1 = fA(uf)
            df1 = dA(uf)
            e1f = fE(uf)
            de1f = dE(uf)
            f2 = fB(ur)
            df2 = dB(ur)
            e1r = fE(ur)
            de1r = dE(ur)

            Tf = np.interp(uf, x, T, left=0.0, right=0.0)
            Tr = np.interp(ur, x, T, left=0.0, right=0.0)
            wmF = wm0 * np.clip((Tf - 0.15) / 0.65, 0.08, 1.0)
            wmR = wm0 * np.clip((Tr - 0.15) / 0.65, 0.08, 1.0)

            denB, numB, resB = block_eval(yB, f1, df1, e1f, de1f, bwB, rwB, wmF, -1.0)
            denA, numA, resA = block_eval(yA, f2, df2, e1r, de1r, bwA, rwA, wmR, +1.0)

            den = denB + denA
            num = numB + numA
            if np.isfinite(den) and den > 1e-10 and np.isfinite(num):
                ds = float(np.clip(num / den, -1.2, 1.2))
            else:
                ds = 0.0
            s = float(np.clip(s + ds, -MAXL, MAXL))

            rB = resB * np.sqrt(np.maximum(bwB * wmF, 1e-12)) / sgB
            rA = resA * np.sqrt(np.maximum(bwA * wmR, 1e-12)) / sgA
            rwB = 1.0 / (1.0 + (rB / 3.5) ** 2)
            rwA = 1.0 / (1.0 + (rA / 3.5) ** 2)
            if it >= 2 and abs(ds) < 3e-4:
                break

        uf = xc - s
        ur = xc + s
        f1 = fA(uf)
        df1 = dA(uf)
        e1f = fE(uf)
        de1f = dE(uf)
        f2 = fB(ur)
        df2 = dB(ur)
        e1r = fE(ur)
        de1r = dE(ur)
        Tf = np.interp(uf, x, T, left=0.0, right=0.0)
        Tr = np.interp(ur, x, T, left=0.0, right=0.0)
        wmF = wm0 * np.clip((Tf - 0.15) / 0.65, 0.08, 1.0)
        wmR = wm0 * np.clip((Tr - 0.15) / 0.65, 0.08, 1.0)

        _, _, resB = block_eval(yB, f1, df1, e1f, de1f, bwB, rwB, wmF, -1.0)
        _, _, resA = block_eval(yA, f2, df2, e1r, de1r, bwA, rwA, wmR, +1.0)

        rB = resB * np.sqrt(np.maximum(bwB * wmF, 1e-12)) / sgB
        rA = resA * np.sqrt(np.maximum(bwA * wmR, 1e-12)) / sgA
        c = 4.0
        aB = np.abs(rB)
        aA = np.abs(rA)
        rhoB = np.where(aB <= c, rB * rB, 2.0 * c * aB - c * c)
        rhoA = np.where(aA <= c, rA * rA, 2.0 * c * aA - c * c)
        lossB = float(np.sum(wmF * rhoB) / max(np.sum(wmF), 1e-9))
        lossA = float(np.sum(wmR * rhoA) / max(np.sum(wmR), 1e-9))
        score = 0.5 * (lossB + lossA)
        drift = abs(s - s0)
        if drift > 2.5:
            score += 0.40 * (drift - 2.5) ** 2
        if abs(s) >= MAXL - 0.5:
            score += 10.0
        return score, s

    best_score = np.inf
    best_s = float(cands[0])
    for s0 in cands:
        sc, sv = refine(s0)
        if np.isfinite(sc) and sc < best_score:
            best_score = sc
            best_s = sv

    return float(np.clip(best_s, -MAXL, MAXL) * STEP)
