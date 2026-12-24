import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
from scipy.interpolate import CubicSpline

STEP = 800.0
MAXL = 102.0
MATCH_MAX = 100.0
MARGIN = 108
NUW = 12.25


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
    q = np.clip(base - L, -0.25, 1.50)
    q = gaussian_filter1d(q, 0.35, mode="nearest")
    d2 = q[2:] - 2.0 * q[1:-1] + q[:-2]
    wq = np.sqrt(np.clip(S[1:-1], 0.05, 4.0))
    sg = np.median(np.abs(d2 * wq)) / (0.67448975 * np.sqrt(6.0))
    sg = max(float(sg), 0.0015)
    return q, S, sg


def atmosphere(T):
    Tc = np.clip(np.asarray(T, dtype=float), 0.03, 1.0)
    e = np.clip(-np.log(Tc), 0.0, 3.5)
    return gaussian_filter1d(e, 0.30, mode="nearest")


def tweight(tv):
    return np.clip((tv - 0.15) / 0.65, 0.12, 1.0)


def coarse_signal(q, S, sg, e, z):
    n = len(q)
    z2 = z * z
    z3 = z2 * z
    X = np.column_stack((np.ones(n), z, z2, z3, e, z * e))
    bw = np.clip(S, 0.05, 4.0)
    rw = np.ones(n)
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


def make_mask(T):
    for th in (0.995, 0.985, 0.97, 0.95, 0.90, 0.80, 0.0):
        ok = T >= th
        if float(np.mean(ok)) >= 0.60:
            return ok.astype(float)
    return np.ones(len(T), dtype=float)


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


def profile_peaks(L, qv, wv, n, topn=4, sep=4.0):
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
        if all(abs(lag - c) > 2.5 for c in out):
            out.append(float(lag))
            if len(out) >= 4:
                break
    return out


def line_peaks(q, S, sg, m, zmin=2.15, dmin=0.012):
    sm = gaussian_filter1d(q, 0.8, mode="nearest")
    sw = np.sqrt(np.clip(S, 0.05, 4.0))
    sig = max(0.55 * sg, 0.0015)
    z = sm * sw / sig
    idx = np.flatnonzero(
        (sm[1:-1] > sm[:-2]) &
        (sm[1:-1] >= sm[2:]) &
        (sm[1:-1] > dmin) &
        (z[1:-1] > zmin) &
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
        ww.append(float(np.clip(z[i] / 2.5, 0.22, 3.0)))
    pos = np.asarray(pos)
    ww = np.asarray(ww)
    if len(pos) > 150:
        keep = np.argsort(ww)[-150:]
        pos = pos[keep]
        ww = ww[keep]
    return pos, ww


def match_candidates(posA, wA, posB, wB, topn=2, kernel=1.25):
    if len(posA) < 2 or len(posB) < 2:
        return []
    dv = posB[:, None] - posA[None, :]
    ratio = np.log(np.maximum(wB[:, None], 0.05) / np.maximum(wA[None, :], 0.05))
    sim = np.exp(-0.5 * (ratio / 0.9) ** 2)
    ww = np.minimum(wB[:, None], wA[None, :]) * sim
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
    dens = gaussian_filter1d(hist, kernel, mode="nearest")
    base = gaussian_filter1d(hist, 25.0, mode="nearest")
    score = dens - 0.90 * base
    grid = -MATCH_MAX + step * np.arange(ng)
    cand = []
    for i in range(2, ng - 2):
        if abs(grid[i]) > MAXL - 1.0:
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
        if all(abs(lag - c) > 2.0 for c in out):
            out.append(lag)
            if len(out) >= topn:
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
        sup = float(np.sum(wA[ok] * np.exp(-0.5 * (dist[ok] / 0.35) ** 2)))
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
        sup = float(np.sum(np.minimum(wA[ok], wB[j[ok]]) *
                           np.exp(-0.5 * (dist[ok] / 0.35) ** 2)))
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
    qA, SA, sgA = prepare(A)
    qB, SB, sgB = prepare(B)
    ca = coarse_signal(qA, SA, sgA, e, z)
    cb = coarse_signal(qB, SB, sgB, e, z)
    m = make_mask(T)

    sel = m > 0.5
    qsa = gaussian_filter1d(ca, 0.8, mode="nearest")
    qsb = gaussian_filter1d(cb, 0.8, mode="nearest")
    if np.count_nonzero(sel) > 30:
        thA = max(0.035, 1.2 * sgA)
        thB = max(0.035, 1.2 * sgB)
        fill = 0.5 * (float(np.mean(qsa[sel] > thA)) +
                      float(np.mean(qsb[sel] > thB)))
        band = 0.5 * (float(np.median(qsa[sel])) +
                      float(np.median(qsb[sel])))
    else:
        fill = 0.0
        band = 0.0

    # Broad-band red-dwarf spectra have both high line occupancy and a
    # positive median; noisy or merely line-rich solar spectra do not.
    is_dense = (fill > 0.48) or (fill > 0.32 and band > 0.015)
    if is_dense:
        s = dense_estimate(ca, cb, T, m, n)
        return float(np.clip(s, -MAXL, MAXL) * STEP)

    sparse = fill < 0.18
    ge, gb = ca, cb
    if fill < 0.12 or sgA > 0.018 or sgB > 0.018:
        ge = gaussian_filter1d(ca, 0.35, mode="nearest")
        gb = gaussian_filter1d(cb, 0.35, mode="nearest")

    gc = global_candidates(ca, cb, m, n)
    posA, wA = line_peaks(ca, SA, sgA, m)
    posB, wB = line_peaks(cb, SB, sgB, m)
    sensitive = False
    if sparse and (len(posA) < 5 or len(posB) < 5):
        posA2, wA2 = line_peaks(ca, SA, sgA, m, zmin=1.65, dmin=0.006)
        posB2, wB2 = line_peaks(cb, SB, sgB, m, zmin=1.65, dmin=0.006)
        if len(posA2) > len(posA) or len(posB2) > len(posB):
            posA, wA, posB, wB = posA2, wA2, posB2, wB2
            sensitive = True
    if sensitive:
        pc = match_candidates(posA, wA, posB, wB, topn=3, kernel=1.55)
    else:
        pc = match_candidates(posA, wA, posB, wB, topn=2, kernel=1.25)

    cands = []
    if fill > 0.22:
        d0 = dense_estimate(ca, cb, T, m, n)
        if abs(d0) <= MAXL:
            cands.append(float(d0))
    max_items = max(len(gc), len(pc))
    for j in range(max_items):
        if j < len(gc):
            v = gc[j]
            if all(abs(v - c) > 2.0 for c in cands):
                cands.append(float(v))
        if j < len(pc):
            v = pc[j]
            if all(abs(v - c) > 2.0 for c in cands):
                cands.append(float(v))
        if len(cands) >= 5:
            break
    if not cands:
        cands = [0.0]
    cands = [float(np.clip(c, -MAXL, MAXL)) for c in cands[:5]]

    fA = CubicSpline(x, ge)
    fB = CubicSpline(x, gb)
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
    wm0 = tweight(T[sl])

    def block_eval(y, fval, dfv, e1, de1, bw, rw, wm, sign):
        sw = np.sqrt(np.maximum(bw * rw * wm, 1e-12))
        X = np.column_stack((one, zc, zc2, zc3, e0, e0z, e1, zc * e1))
        Xw = X * sw[:, None]
        yf = (y - fval) * sw
        H = Xw.T @ Xw
        J = sign * (dfv + de1 * 0.0)  # placeholder kept out of coefficient fit
        # J depends on the fitted shifted-atmosphere slope below; build after coef.
        rhs0 = Xw.T @ yf
        sol0 = lin_solve(H, rhs0)
        coef = sol0
        res = (y - fval) - X @ coef
        q1 = coef[6] + coef[7] * zc
        J = sign * (dfv + q1 * de1)
        Jw = J * sw
        hxd = Xw.T @ Jw
        hdd = float(Jw @ Jw)
        gd = float(Jw @ yf)
        sol = lin_solve(H, np.column_stack((rhs0, hxd)))
        coef = sol[:, 0]
        zsol = sol[:, 1]
        res = (y - fval) - X @ coef
        num = gd - float(hxd @ coef)
        den = hdd - float(hxd @ zsol)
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
            rwB = 1.0 / (1.0 + rB * rB / NUW)
            rwA = 1.0 / (1.0 + rA * rA / NUW)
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
        lossB = float(np.sum(wmF * rhoB) / max(float(np.sum(wmF)), 1e-9))
        lossA = float(np.sum(wmR * rhoA) / max(float(np.sum(wmR)), 1e-9))
        score = 0.5 * (lossB + lossA)
        drift = abs(s - s0)
        if drift > 3.0:
            score += 0.35 * (drift - 3.0) ** 2
        if abs(s) >= MAXL - 0.5:
            score += 10.0
        if not np.isfinite(score):
            score = np.inf
        return score, s

    best_score = np.inf
    best_s = float(np.clip(cands[0], -MAXL, MAXL))
    for s0 in cands:
        sc, sv = refine(float(np.clip(s0, -MAXL, MAXL)))
        if np.isfinite(sc):
            sup = line_support(sv, posA, wA, posB, wB)
            if fill < 0.14:
                sc -= 0.060 * sup
            else:
                sc -= 0.025 * sup
            agree = (any(abs(s0 - g) <= 2.5 for g in gc) and
                     any(abs(s0 - q) <= 2.5 for q in pc))
            if agree:
                sc -= 0.015
            if np.isfinite(sc) and sc < best_score:
                best_score = sc
                best_s = sv

    return float(np.clip(best_s, -MAXL, MAXL) * STEP)
