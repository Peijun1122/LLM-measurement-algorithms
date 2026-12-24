import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d, median_filter
from scipy.interpolate import CubicSpline

STEP = 800.0
MAXL = 88.0
MATCH_MAX = 82.0
MARGIN = 94


def lin_solve(H, g):
    k = H.shape[0]
    tr = max(float(np.trace(H)) / max(k, 1), 1e-14)
    A = H + 1e-9 * tr * np.eye(k)
    try:
        return np.linalg.solve(A, g)
    except Exception:
        return np.linalg.lstsq(A, g, rcond=None)[0]


def prepare(S, T):
    S = np.asarray(S, dtype=float)
    T = np.clip(np.asarray(T, dtype=float), 0.0, 1.0)
    n = len(S)
    P = np.clip(S, 0.02, None)
    lp = np.log(P)

    # Direct physical removal of the known Earth-atmosphere transmission.
    Pc = P / np.clip(T, 0.25, 1.0)

    bad = (~np.isfinite(S)) | (S <= 0.02)
    med5 = median_filter(lp, size=5, mode="nearest")
    bad |= (lp - med5) > 0.32

    dif = np.abs(np.diff(lp))
    edge = np.flatnonzero((dif > 0.55) & (np.minimum(T[:-1], T[1:]) > 0.985))
    if len(edge):
        bad[edge] = True
        bad[edge + 1] = True

    sm = np.convolve(lp, np.ones(7) / 7.0, mode="same")
    sd = np.abs(sm[:-8] - sm[8:])
    st = np.flatnonzero((sd > 0.45) & (T[4:n - 4] > 0.985))
    if len(st):
        bad[st + 4] = True

    if bad.any():
        bad = np.convolve(bad.astype(float), np.ones(5), mode="same") > 0.0
    good = ~bad

    L = np.log(np.clip(Pc, 0.005, None))
    base = percentile_filter(L, 95, size=201, mode="nearest")
    base = gaussian_filter1d(base, 60.0, mode="nearest")
    q = np.clip(base - L, -0.30, 1.60)
    q = gaussian_filter1d(q, 0.35, mode="nearest")
    q[bad] = 0.0

    d2 = q[2:] - 2.0 * q[1:-1] + q[:-2]
    wq = np.sqrt(np.clip(S[1:-1], 0.05, 4.0))
    sel = (~bad[1:-1]) & (T[1:-1] > 0.5)
    vals = np.abs(d2[sel] * wq[sel]) if np.count_nonzero(sel) > 50 else np.abs(d2 * wq)
    sg = np.median(vals) / (0.67448975 * np.sqrt(6.0))
    sg = max(float(sg), 0.0014)
    return q, S, sg, good


def atmosphere(T):
    Tc = np.clip(np.asarray(T, dtype=float), 0.03, 1.0)
    e = np.clip(-np.log(Tc), 0.0, 3.5)
    return gaussian_filter1d(e, 0.3, mode="nearest")


def make_mask(T, goodA, goodB):
    base = goodA & goodB
    for th in (0.995, 0.985, 0.97, 0.95, 0.90, 0.80, 0.50, 0.0):
        ok = base & (T >= th)
        if float(np.mean(ok)) >= 0.60:
            return ok.astype(float)
    return base.astype(float)


def coarse_signal(q, S, sg, e, z, good):
    n = len(q)
    z2 = z * z
    z3 = z2 * z
    X = np.column_stack((np.ones(n), z, z2, z3, e, z * e))
    bw = np.clip(S, 0.05, 4.0)
    rw = good.astype(float)
    res = q.copy()
    for _ in range(4):
        sw = np.sqrt(np.maximum(bw * rw, 1e-12))
        Xw = X * sw[:, None]
        coef = lin_solve(Xw.T @ Xw, Xw.T @ (q * sw))
        res = q - X @ coef
        r = res * np.sqrt(bw) / sg
        rw = good / (1.0 + (r / 4.0) ** 2)
    res = np.clip(res, -0.35, 1.25)
    hi = res > 0.70
    if np.any(hi):
        res[hi] = 0.70 + 0.50 * np.tanh((res[hi] - 0.70) / 0.50)
    res[~good] = 0.0
    return res


def norm_corr(a, b, m, maxlag):
    n = len(a)
    N = 2 * n
    sel = m > 0.5
    if np.count_nonzero(sel) < 20:
        sel = np.ones(n, dtype=bool)
    aa = (a - float(np.mean(a[sel]))) * m
    bb = (b - float(np.mean(b[sel]))) * m
    Fa = np.fft.rfft(aa, N)
    Fb = np.fft.rfft(bb, N)
    Fa2 = np.fft.rfft(aa * aa, N)
    Fb2 = np.fft.rfft(bb * bb, N)
    Fm = np.fft.rfft(m, N)
    Cn = np.fft.irfft(np.conj(Fa) * Fb, N)
    Cea = np.fft.irfft(np.conj(Fa2) * Fm, N)
    Ceb = np.fft.irfft(np.conj(Fm) * Fb2, N)
    Cw = np.fft.irfft(np.conj(Fm) * Fm, N)
    L = np.arange(-maxlag, maxlag + 1, dtype=int)
    ind = L % N
    den = np.sqrt(np.maximum(Cea[ind], 0.0) * np.maximum(Ceb[ind], 0.0))
    qv = np.where(den > 1e-12, Cn[ind] / np.maximum(den, 1e-12), -1.0)
    return L, qv, Cw[ind]


def sub_peak(qv, i):
    off = 0.0
    if 0 < i < len(qv) - 1:
        d = qv[i - 1] - 2.0 * qv[i] + qv[i + 1]
        if d < -1e-12:
            off = 0.5 * (qv[i - 1] - qv[i + 1]) / d
            off = float(np.clip(off, -0.8, 0.8))
    return off


def profile_peaks(L, qv, wv, n, topn=5, sep=4.0):
    cand = []
    for i in range(1, len(L) - 1):
        if wv[i] < 0.12 * n:
            continue
        if qv[i] >= qv[i - 1] and qv[i] >= qv[i + 1]:
            cand.append((float(qv[i]), float(L[i]) + sub_peak(qv, i)))
    if not cand:
        i = int(np.argmax(qv))
        cand = [(float(qv[i]), float(L[i]) + sub_peak(qv, i))]
    cand.sort(reverse=True)
    out = []
    for sc, lag in cand:
        if all(abs(lag - c) > sep for c, _ in out):
            out.append((sc, lag))
            if len(out) >= topn:
                break
    return out


def global_candidates(ca, cb, m, n):
    scores = []
    for sm in (0.0, 1.2):
        if sm > 0.0:
            aa = gaussian_filter1d(ca, sm, mode="nearest")
            bb = gaussian_filter1d(cb, sm, mode="nearest")
        else:
            aa, bb = ca, cb
        L, qv, wv = norm_corr(aa, bb, m, int(MAXL))
        for sc, lag in profile_peaks(L, qv, wv, n, topn=4, sep=4.0):
            scores.append((sc, lag))
    scores.sort(reverse=True)
    out = []
    for sc, lag in scores:
        if all(abs(lag - c) > 3.0 for c in out):
            out.append(float(lag))
            if len(out) >= 4:
                break
    return out


def line_peaks(q, S, sg, m):
    sm = gaussian_filter1d(q, 0.8, mode="nearest")
    sw = np.sqrt(np.clip(S, 0.05, 4.0))
    sig = max(sg, 0.0015)
    z = sm * sw / sig
    idx = np.flatnonzero(
        (sm[1:-1] > sm[:-2]) &
        (sm[1:-1] >= sm[2:]) &
        (sm[1:-1] > 0.012) &
        (z[1:-1] > 2.35) &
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
        ww.append(float(np.clip(z[i] / 2.5, 0.25, 4.0)))
    pos = np.asarray(pos)
    ww = np.asarray(ww)
    if len(pos) > 140:
        keep = np.argsort(ww)[-140:]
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
            d2 = score[i - 1] - 2.0 * score[i] + score[i + 1]
            off = 0.0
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


def line_support(s, posA, wA, posB, wB):
    if len(posA) == 0 or len(posB) == 0:
        return 0.0
    target = posA + s
    if len(posB) == 1:
        dist = np.abs(posB[0] - target)
        ok = dist < 0.80
        if not np.any(ok):
            return 0.0
        sup = float(np.sum(np.minimum(wA[ok], wB[0])))
    else:
        idx = np.searchsorted(posB, target)
        idx = np.clip(idx, 1, len(posB) - 1)
        d1 = np.abs(posB[idx] - target)
        d0 = np.abs(posB[idx - 1] - target)
        j = np.where(d0 < d1, idx - 1, idx)
        dist = np.minimum(d0, d1)
        ok = dist < 0.80
        if not np.any(ok):
            return 0.0
        sup = float(np.sum(np.minimum(wA[ok], wB[j[ok]])))
    return float(np.clip(sup / max(float(np.sum(wA)), 1e-9), 0.0, 1.0))


def plain_ccf(a, b):
    n = len(a)
    h = np.hanning(n) ** 0.25
    aa = (a - float(np.mean(a))) * h
    bb = (b - float(np.mean(b))) * h
    c = np.fft.irfft(np.conj(np.fft.rfft(aa, 2 * n)) * np.fft.rfft(bb, 2 * n), 2 * n)
    L = np.arange(-int(MAXL), int(MAXL) + 1, dtype=int)
    qv = c[L] / np.maximum(1.0 - np.abs(L) / n, 1e-3)
    i = int(np.argmax(qv))
    return float(L[i]) + sub_peak(qv, i)


def dense_estimate(ca, cb, T, m, n):
    if float(np.mean(T >= 0.995)) > 0.96:
        return plain_ccf(ca, cb)
    best = -np.inf
    best_lag = 0.0
    for sm in (0.0, 1.0):
        if sm > 0.0:
            aa = gaussian_filter1d(ca, sm, mode="nearest")
            bb = gaussian_filter1d(cb, sm, mode="nearest")
        else:
            aa, bb = ca, cb
        L, qv, wv = norm_corr(aa, bb, m, int(MAXL))
        good = wv >= 0.12 * n
        if not np.any(good):
            continue
        qq = np.where(good, qv, -2.0)
        i = int(np.argmax(qq))
        if qq[i] > best:
            best = float(qq[i])
            best_lag = float(L[i]) + sub_peak(qq, i)
    return best_lag


def estimate(A, B, T):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    T = np.clip(np.asarray(T, dtype=float), 0.0, 1.0)
    n = len(A)
    x = np.arange(n, dtype=float)
    z = (x - 0.5 * (n - 1)) / (0.5 * (n - 1))

    e = atmosphere(T)
    qA, SA, sgA, goodA = prepare(A, T)
    qB, SB, sgB, goodB = prepare(B, T)
    ca = coarse_signal(qA, SA, sgA, e, z, goodA)
    cb = coarse_signal(qB, SB, sgB, e, z, goodB)
    m = make_mask(T, goodA, goodB)

    sel = m > 0.5
    qsa = gaussian_filter1d(ca, 0.8, mode="nearest")
    qsb = gaussian_filter1d(cb, 0.8, mode="nearest")
    if np.count_nonzero(sel) > 30:
        thA = max(0.035, 1.2 * sgA)
        thB = max(0.035, 1.2 * sgB)
        fill = 0.5 * (float(np.mean(qsa[sel] > thA)) + float(np.mean(qsb[sel] > thB)))
    else:
        fill = 0.0

    fA = CubicSpline(x, ca)
    fB = CubicSpline(x, cb)
    fE = CubicSpline(x, e)
    dA = fA.derivative()
    dB = fB.derivative()
    dE = fE.derivative()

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

    def tweight(tv):
        return np.clip((tv - 0.15) / 0.65, 0.12, 1.0)

    baseB = tweight(T[sl]) * goodB[sl]
    baseA = tweight(T[sl]) * goodA[sl]

    def block_eval(y, fval, dfv, e1, de1, bw, rw, wm, sign):
        sw = np.sqrt(np.maximum(bw * rw * wm, 1e-12))
        X = np.column_stack((one, zc, zc2, zc3, e0, e0z, e1, e1 * zc))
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
        return den, num, res, Jw, sw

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
            gAf = np.interp(uf, x, goodA.astype(float), left=0.0, right=0.0)
            gBr = np.interp(ur, x, goodB.astype(float), left=0.0, right=0.0)
            wmF = baseB * tweight(Tf) * gAf
            wmR = baseA * tweight(Tr) * gBr

            denB, numB, resB, _, _ = block_eval(yB, f1, df1, e1f, de1f, bwB, rwB, wmF, -1.0)
            denA, numA, resA, _, _ = block_eval(yA, f2, df2, e1r, de1r, bwA, rwA, wmR, +1.0)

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
        gAf = np.interp(uf, x, goodA.astype(float), left=0.0, right=0.0)
        gBr = np.interp(ur, x, goodB.astype(float), left=0.0, right=0.0)
        wmF = baseB * tweight(Tf) * gAf
        wmR = baseA * tweight(Tr) * gBr

        _, _, resB, JwB, swB = block_eval(yB, f1, df1, e1f, de1f, bwB, rwB, wmF, -1.0)
        _, _, resA, JwA, swA = block_eval(yA, f2, df2, e1r, de1r, bwA, rwA, wmR, +1.0)

        rB = resB * np.sqrt(np.maximum(bwB * wmF, 1e-12)) / sgB
        rA = resA * np.sqrt(np.maximum(bwA * wmR, 1e-12)) / sgA
        c = 4.0
        aB = np.abs(rB)
        aA = np.abs(rA)
        rhoB = np.where(aB <= c, rB * rB, 2.0 * c * aB - c * c)
        rhoA = np.where(aA <= c, rA * rA, 2.0 * c * aA - c * c)
        lossB = float(np.sum(wmF * rhoB) / max(float(np.sum(wmF)), 1e-9))
        lossA = float(np.sum(wmR * rhoA) / max(float(np.sum(wmR)), 1e-9))

        # Local gradient coherence: true shift makes all spectral blocks agree.
        g_arr = JwB * resB * swB + JwA * resA * swA
        h_arr = JwB * JwB + JwA * JwA
        edges = np.linspace(0, Nw, 7).astype(int)
        Q = 0.0
        for k in range(6):
            i, j = edges[k], edges[k + 1]
            gb = float(np.sum(g_arr[i:j]))
            hb = float(np.sum(h_arr[i:j]))
            if hb > 1e-12:
                Q += gb * gb / hb
        htot = float(np.sum(h_arr))
        qcoh = Q / max(htot, 1e-12)

        score = 0.5 * (lossB + lossA) + 0.40 * min(qcoh, 4.0)
        drift = abs(s - s0)
        if drift > 3.0:
            score += 0.35 * (drift - 3.0) ** 2
        if abs(s) >= MAXL - 0.5:
            score += 10.0
        if not np.isfinite(score):
            score = np.inf
        return score, s

    # Dense spectra: start from the broad line-comb peak and refine only there.
    if fill > 0.42:
        de = dense_estimate(ca, cb, T, m, n)
        sc, sv = refine(de)
        if np.isfinite(sc) and abs(sv - de) <= 2.5:
            return float(np.clip(sv, -MAXL, MAXL) * STEP)
        return float(np.clip(de, -MAXL, MAXL) * STEP)

    gc = global_candidates(ca, cb, m, n)
    posA, wA = line_peaks(ca, SA, sgA, m)
    posB, wB = line_peaks(cb, SB, sgB, m)
    pc = match_candidates(posA, wA, posB, wB)

    cands = []
    for j in range(max(len(gc), len(pc))):
        if j < len(gc):
            v = gc[j]
            if all(abs(v - c) > 2.5 for c in cands):
                cands.append(float(v))
        if j < len(pc):
            v = pc[j]
            if all(abs(v - c) > 2.5 for c in cands):
                cands.append(float(v))
        if len(cands) >= 5:
            break
    if not cands:
        cands = [0.0]

    best_score = np.inf
    best_s = float(np.clip(cands[0], -MAXL, MAXL))
    for s0 in cands:
        sc, sv = refine(float(np.clip(s0, -MAXL, MAXL)))
        if np.isfinite(sc):
            sup = line_support(sv, posA, wA, posB, wB)
            sc -= 0.08 * sup
            if np.isfinite(sc) and sc < best_score:
                best_score = sc
                best_s = sv

    return float(np.clip(best_s, -MAXL, MAXL) * STEP)
