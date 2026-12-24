import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
from scipy.interpolate import CubicSpline

STEP = 800.0
MAXL = 88
MATCH_MAX = 82.0


def lin_solve(H, g):
    k = H.shape[0]
    tr = max(float(np.trace(H)) / max(k, 1), 1e-14)
    A = H + 1e-9 * tr * np.eye(k)
    try:
        return np.linalg.solve(A, g)
    except Exception:
        return np.linalg.lstsq(A, g, rcond=None)[0]


def prepare(S):
    S = np.asarray(S, dtype=float)
    P = np.clip(S, 0.02, None)
    L = np.log(P)
    base = percentile_filter(L, 95, size=201, mode="nearest")
    base = gaussian_filter1d(base, 60.0, mode="nearest")
    q = np.clip(base - L, -0.25, 1.5)
    q = gaussian_filter1d(q, 0.35, mode="nearest")
    d2 = q[2:] - 2.0 * q[1:-1] + q[:-2]
    wq = np.sqrt(np.clip(S[1:-1], 0.05, 4.0))
    sg = np.median(np.abs(d2 * wq)) / (0.67448975 * np.sqrt(6.0))
    sg = max(float(sg), 0.0015)
    return q, S, sg


def atmosphere(T):
    Tc = np.clip(np.asarray(T, dtype=float), 0.03, 1.0)
    e = np.clip(-np.log(Tc), 0.0, 3.5)
    return gaussian_filter1d(e, 0.3, mode="nearest")


def make_mask(T):
    for th in (0.995, 0.985, 0.97, 0.95, 0.90, 0.80, 0.0):
        ok = T >= th
        if float(np.mean(ok)) >= 0.60:
            return ok.astype(float)
    return np.ones(len(T), dtype=float)


def coarse_signal(q, S, sg, e, z):
    n = len(q)
    z2 = z * z
    z3 = z2 * z
    X = np.column_stack((np.ones(n), z, z2, z3, e, z * e))
    bw = np.clip(S, 0.05, 4.0)
    rw = np.ones(n)
    coef = np.zeros(6)
    res = q.copy()
    for _ in range(4):
        sw = np.sqrt(bw * rw)
        Xw = X * sw[:, None]
        coef = lin_solve(Xw.T @ Xw, Xw.T @ (q * sw))
        res = q - X @ coef
        r = res * np.sqrt(bw) / sg
        rw = 1.0 / (1.0 + (r / 4.0) ** 2)
    res = np.clip(res, -0.35, 1.25)
    hi = res > 0.70
    if np.any(hi):
        res = res.copy()
        res[hi] = 0.70 + 0.50 * np.tanh((res[hi] - 0.70) / 0.50)
    return res


def fixed_corr_profile(a, b, m):
    n = len(a)
    M = MAXL
    L = n - 2 * M
    aT = a[M:n - M]
    mT = m[M:n - M]

    W = np.correlate(m, mT, mode="valid")
    WA = np.correlate(m, mT * aT, mode="valid")
    WA2 = np.correlate(m, mT * aT * aT, mode="valid")
    bm = b * m
    WB = np.correlate(bm, mT, mode="valid")
    WB2 = np.correlate(bm * b, mT, mode="valid")
    SAB = np.correlate(bm, mT * aT, mode="valid")

    ws = np.maximum(W, 1e-9)
    meanA = WA / ws
    meanB = WB / ws
    SSA = np.maximum(WA2 - WA * meanA, 0.0)
    SSB = np.maximum(WB2 - WB * meanB, 0.0)
    SABc = SAB - WA * meanB
    den = np.sqrt(np.maximum(SSA * SSB, 1e-18))
    valid = (W > max(50.0, 0.14 * L)) & (den > 1e-10)
    prof = np.full(len(W), -1.0)
    prof[valid] = SABc[valid] / den[valid]
    return np.clip(prof, -1.0, 1.0), valid


def sub_peak(prof, i, rad=1, valid=None):
    r = rad
    if i - r < 0 or i + r >= len(prof):
        r = 1
    if i - r < 0 or i + r >= len(prof):
        return 0.0
    if valid is not None and not np.all(valid[i - r:i + r + 1]):
        r = 1
        if i - 1 < 0 or i + 1 >= len(prof):
            return 0.0
        if valid is not None and not np.all(valid[i - 1:i + 2]):
            return 0.0
        r = 1
    dx = np.arange(-r, r + 1, dtype=float)
    y = prof[i - r:i + r + 1]
    try:
        cf = np.polyfit(dx, y, 2)
        if cf[0] < -1e-12:
            off = -cf[1] / (2.0 * cf[0])
            if not np.isfinite(off):
                off = 0.0
            return float(np.clip(off, -0.85, 0.85))
    except Exception:
        pass
    d = prof[i - 1] - 2.0 * prof[i] + prof[i + 1]
    if d < -1e-12:
        return float(np.clip(0.5 * (prof[i - 1] - prof[i + 1]) / d, -0.85, 0.85))
    return 0.0


def profile_peaks(lags, prof, valid, topn=4, sep=4.0, minv=-0.6):
    cand = []
    m = len(prof)
    for i in range(1, m - 1):
        if not valid[i]:
            continue
        if prof[i] >= prof[i - 1] and prof[i] >= prof[i + 1] and prof[i] > minv:
            cand.append((float(prof[i]), float(lags[i]) + sub_peak(prof, i, 1, valid)))
    if not cand:
        good = np.where(valid)[0]
        if len(good) == 0:
            return []
        i = int(good[int(np.argmax(prof[good]))])
        cand = [(float(prof[i]), float(lags[i]) + sub_peak(prof, i, 1, valid))]
    cand.sort(reverse=True)
    out = []
    for sc, lag in cand:
        if all(abs(lag - c) > sep for c, _ in out):
            out.append((sc, lag))
            if len(out) >= topn:
                break
    return out


def line_positions(u, S, sg, m):
    sm = gaussian_filter1d(u * m, 0.75, mode="nearest")
    sig = max(sg, 1e-4)
    idx = np.flatnonzero(
        (sm[1:-1] > sm[:-2]) &
        (sm[1:-1] >= sm[2:]) &
        (sm[1:-1] > 2.15 * sig) &
        (m[1:-1] > 0.5)
    ) + 1
    idx = idx[(idx >= 3) & (idx <= len(sm) - 4)]
    if len(idx) == 0:
        return np.zeros(0), np.zeros(0)
    pos = []
    ww = []
    for i in idx:
        d = sm[i - 1] - 2.0 * sm[i] + sm[i + 1]
        off = 0.0
        if d < -1e-12:
            off = 0.5 * (sm[i - 1] - sm[i + 1]) / d
            off = float(np.clip(off, -0.55, 0.55))
        pos.append(float(i) + off)
        ww.append(float(np.clip(sm[i] / max(2.5 * sig, 1e-9), 0.25, 4.0)))
    pos = np.asarray(pos)
    ww = np.asarray(ww)
    if len(pos) > 150:
        keep = np.argsort(ww)[-150:]
        pos = pos[keep]
        ww = ww[keep]
    return pos, ww


def match_candidates(posA, wA, posB, wB):
    if len(posA) < 2 or len(posB) < 2:
        return []
    dv = posB[:, None] - posA[None, :]
    ww = np.minimum(wB[:, None], wA[None, :])
    ok = np.abs(dv) <= MATCH_MAX
    if not np.any(ok):
        return []
    d = dv[ok]
    w = ww[ok]
    step = 0.25
    ng = int(round(2.0 * MATCH_MAX / step)) + 1
    bins = np.rint((d + MATCH_MAX) / step).astype(int)
    bins = np.clip(bins, 0, ng - 1)
    hist = np.zeros(ng, dtype=float)
    np.add.at(hist, bins, w)
    dens = gaussian_filter1d(hist, 1.25, mode="nearest")
    base = gaussian_filter1d(hist, 25.0, mode="nearest")
    score = dens - 0.90 * base
    grid = -MATCH_MAX + step * np.arange(ng)
    cand = []
    for i in range(2, ng - 2):
        if abs(grid[i]) > 80.0:
            continue
        if score[i] >= score[i - 1] and score[i] >= score[i + 1] and score[i] > 0.0:
            off = 0.0
            d2 = score[i - 1] - 2.0 * score[i] + score[i + 1]
            if d2 < -1e-12:
                off = float(np.clip(0.5 * (score[i - 1] - score[i + 1]) / d2, -0.8, 0.8))
            cand.append((float(score[i]), float(grid[i] + off * step)))
    if not cand:
        return []
    cand.sort(reverse=True)
    out = []
    for sc, lag in cand:
        if all(abs(lag - c) > 2.2 for c in out):
            out.append(lag)
            if len(out) >= 2:
                break
    return out


def plain_ccf(a, b):
    n = len(a)
    h = np.hanning(n) ** 0.25
    aa = (a - float(np.mean(a))) * h
    bb = (b - float(np.mean(b))) * h
    c = np.fft.irfft(np.conj(np.fft.rfft(aa, 2 * n)) * np.fft.rfft(bb, 2 * n), 2 * n)
    L = np.arange(-MAXL, MAXL + 1, dtype=int)
    qv = c[L] / np.maximum(1.0 - np.abs(L) * 1.0 / n, 1e-3)
    i = int(np.argmax(qv))
    return float(L[i]) + sub_peak(qv, i, 1)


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

    wA = np.sqrt(np.clip(SA, 0.05, 4.0))
    wB = np.sqrt(np.clip(SB, 0.05, 4.0))
    uA = ca * wA * m
    uB = cb * wB * m

    lags = np.arange(-MAXL, MAXL + 1, dtype=float)
    rawA = gaussian_filter1d(uA, 0.45, mode="nearest")
    rawB = gaussian_filter1d(uB, 0.45, mode="nearest")
    p_raw, v_raw = fixed_corr_profile(rawA, rawB, m)

    # Dense spectra: the full line comb gives a clean, broad CCF peak.
    sel = m > 0.5
    if np.count_nonzero(sel) > 30:
        qsa = gaussian_filter1d(ca, 0.8, mode="nearest")
        qsb = gaussian_filter1d(cb, 0.8, mode="nearest")
        thA = max(0.035, 1.2 * sgA)
        thB = max(0.035, 1.2 * sgB)
        fill = 0.5 * (float(np.mean(qsa[sel] > thA)) + float(np.mean(qsb[sel] > thB)))
    else:
        fill = 0.0

    if fill > 0.32:
        clean_frac = float(np.mean(T >= 0.995))
        if clean_frac > 0.96:
            s = plain_ccf(ca, cb)
        else:
            if np.any(v_raw):
                i = int(np.argmax(np.where(v_raw, p_raw, -2.0)))
                s = float(lags[i]) + sub_peak(p_raw, i, 2, v_raw)
            else:
                s = plain_ccf(ca, cb)
        return float(np.clip(s, -MAXL, MAXL) * STEP)

    # Rectified strong-line channel and derivative channel.
    thrA = max(1.05 * sgA, 1e-3)
    thrB = max(1.05 * sgB, 1e-3)
    sA = gaussian_filter1d(uA, 0.80, mode="nearest")
    sB = gaussian_filter1d(uB, 0.80, mode="nearest")
    strongA = np.maximum(sA - thrA, 0.0)
    strongB = np.maximum(sB - thrB, 0.0)
    p_str, v_str = fixed_corr_profile(strongA, strongB, m)

    dA_c = gaussian_filter1d(uA, 0.85, order=1, mode="nearest")
    dB_c = gaussian_filter1d(uB, 0.85, order=1, mode="nearest")
    p_der, v_der = fixed_corr_profile(dA_c, dB_c, m)

    tot = 1.00 * np.where(v_raw, p_raw, 0.0)
    wsum = 1.00 * v_raw.astype(float)
    tot += 0.70 * np.where(v_str, p_str, 0.0)
    wsum += 0.70 * v_str.astype(float)
    tot += 0.45 * np.where(v_der, p_der, 0.0)
    wsum += 0.45 * v_der.astype(float)
    v_comb = wsum > 1e-9
    p_comb = np.full_like(tot, -1.0)
    p_comb[v_comb] = tot[v_comb] / wsum[v_comb]

    cands = []
    for sc, lag in profile_peaks(lags, p_comb, v_comb, topn=4, sep=4.0, minv=-0.5):
        cands.append(lag)
    for sc, lag in profile_peaks(lags, p_raw, v_raw, topn=2, sep=4.0, minv=-0.5):
        if all(abs(lag - c) > 2.5 for c in cands):
            cands.append(lag)
    if np.any(v_str):
        for sc, lag in profile_peaks(lags, p_str, v_str, topn=2, sep=4.0, minv=-0.2):
            if all(abs(lag - c) > 2.5 for c in cands):
                cands.append(lag)

    posA, lwA = line_positions(uA, SA, sgA, m)
    posB, lwB = line_positions(uB, SB, sgB, m)
    for lag in match_candidates(posA, lwA, posB, lwB):
        if all(abs(lag - c) > 2.5 for c in cands):
            cands.append(lag)

    if not cands:
        if np.any(v_comb):
            i = int(np.argmax(np.where(v_comb, p_comb, -2.0)))
            cands = [float(lags[i]) + sub_peak(p_comb, i, 1, v_comb)]
        else:
            cands = [0.0]
    cands = [float(np.clip(c, -MAXL, MAXL)) for c in cands[:6]]

    # Extra matched smoothing only when the line signal is weak or noisy.
    extra = 0.35 if (fill < 0.12 or sgA > 0.018 or sgB > 0.018) else 0.0
    if extra > 0.0:
        fA_arr = gaussian_filter1d(ca, extra, mode="nearest")
        fB_arr = gaussian_filter1d(cb, extra, mode="nearest")
    else:
        fA_arr, fB_arr = ca, cb

    fA = CubicSpline(x, fA_arr)
    fB = CubicSpline(x, fB_arr)
    fE = CubicSpline(x, e)
    dA = fA.derivative()
    dB = fB.derivative()
    dE = fE.derivative()

    MARGIN = 94
    xc = np.arange(MARGIN, n - MARGIN, dtype=float)
    sl = slice(MARGIN, n - MARGIN)
    zc = (xc - 0.5 * (n - 1)) / (0.5 * (n - 1))
    one = np.ones_like(xc)
    zc2 = zc * zc
    zc3 = zc2 * zc
    e0 = e[sl]
    e0z = e0 * zc
    yB = cb[sl]
    yA = ca[sl]
    bwB = np.clip(SB[sl], 0.05, 4.0)
    bwA = np.clip(SA[sl], 0.05, 4.0)
    Nw = len(xc)
    wm0 = np.clip((T[sl] - 0.15) / 0.65, 0.12, 1.0)

    def tweight(tv):
        return np.clip((tv - 0.15) / 0.65, 0.12, 1.0)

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

            Tf = np.interp(uf, x, T)
            Tr = np.interp(ur, x, T)
            wmF = wm0 * tweight(Tf)
            wmR = wm0 * tweight(Tr)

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
        Tf = np.interp(uf, x, T)
        Tr = np.interp(ur, x, T)
        wmF = wm0 * tweight(Tf)
        wmR = wm0 * tweight(Tr)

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
        if drift > 3.0:
            score += 0.35 * (drift - 3.0) ** 2
        if abs(s) >= MAXL - 0.5:
            score += 10.0
        return score, s

    best_score = np.inf
    best_s = cands[0]
    for s0 in cands:
        sc, sv = refine(s0)
        if np.any(v_comb):
            cv = float(np.interp(sv, lags, p_comb))
            sc += -0.07 * float(np.clip(cv, -1.0, 1.0))
        if np.isfinite(sc) and sc < best_score:
            best_score = sc
            best_s = sv

    return float(np.clip(best_s, -MAXL, MAXL) * STEP)
