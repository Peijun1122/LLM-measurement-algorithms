import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
from scipy.interpolate import CubicSpline

STEP = 800.0
MAXL = 96.0
MATCH_MAX = 90.0
MARGIN = 100


def lin_solve(H, g):
    k = H.shape[0]
    tr = max(float(np.trace(H)) / max(k, 1), 1e-14)
    A = H + 1e-9 * tr * np.eye(k)
    try:
        return np.linalg.solve(A, g)
    except Exception:
        return np.linalg.lstsq(A, g, rcond=None)[0]


def reg_inv(H):
    k = H.shape[0]
    tr = max(float(np.trace(H)) / max(k, 1), 1e-14)
    A = H + 1e-9 * tr * np.eye(k)
    try:
        return np.linalg.inv(A)
    except Exception:
        return np.linalg.pinv(A)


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
        if all(abs(lag - c) > 3.0 for c in out):
            out.append(float(lag))
            if len(out) >= 4:
                break
    return out


def line_peaks(q, S, sg, m, zth=2.15):
    sm = gaussian_filter1d(q, 0.8, mode="nearest")
    sw = np.sqrt(np.clip(S, 0.05, 4.0))
    sig = max(0.55 * sg, 0.0015)
    z = sm * sw / sig
    idx = np.flatnonzero(
        (sm[1:-1] > sm[:-2]) &
        (sm[1:-1] >= sm[2:]) &
        (sm[1:-1] > 0.012) &
        (z[1:-1] > zth) &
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
        ww.append(float(np.clip(z[i] / 2.5, 0.25, 3.0)))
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
    dens = gaussian_filter1d(hist, 1.25, mode="nearest")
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
        if all(abs(lag - c) > 2.2 for c in out):
            out.append(lag)
            if len(out) >= 2:
                break
    return out


def match_one(target, wt, pos, wp):
    if len(pos) == 0 or len(target) == 0:
        return 0.0, 0.0
    if len(pos) == 1:
        dist = np.abs(target - pos[0])
        wnear = np.full(len(target), wp[0], dtype=float)
    else:
        idx = np.searchsorted(pos, target)
        idx = np.clip(idx, 1, len(pos) - 1)
        d1 = np.abs(pos[idx] - target)
        d0 = np.abs(pos[idx - 1] - target)
        j = np.where(d0 < d1, idx - 1, idx)
        dist = np.minimum(d0, d1)
        wnear = wp[j]
    ok = dist < 0.80
    if not np.any(ok):
        return 0.0, 0.0
    ratio = np.log(np.maximum(wnear[ok], 0.05) / np.maximum(wt[ok], 0.05))
    sim = np.exp(-0.5 * (ratio / 0.9) ** 2)
    val = np.minimum(wt[ok], wnear[ok]) * np.exp(-0.5 * (dist[ok] / 0.35) ** 2) * sim
    return float(np.sum(val)), float(np.count_nonzero(dist < 0.55))


def line_support(s, posA, wA, posB, wB, n):
    if len(posA) == 0 or len(posB) == 0:
        return 0.0
    lo = float(MARGIN)
    hi = float(n - MARGIN - 1)
    bc = (posB >= lo) & (posB <= hi)
    ac = (posA >= lo) & (posA <= hi)

    # Forward: A lines shifted into the central B window, matched to central B lines.
    ta = posA + s
    va = (ta >= lo) & (ta <= hi)
    f = 0.0
    cf = 0.0
    if np.any(va) and np.any(bc):
        num, cf = match_one(ta[va], wA[va], posB[bc], wB[bc])
        f = num / max(float(np.sum(wA[va])), 1e-9)

    # Reverse: B lines shifted back into the central A window, matched to central A lines.
    tb = posB - s
    vb = (tb >= lo) & (tb <= hi)
    r = 0.0
    cr = 0.0
    if np.any(vb) and np.any(ac):
        num, cr = match_one(tb[vb], wB[vb], posA[ac], wA[ac])
        r = num / max(float(np.sum(wB[vb])), 1e-9)

    frac = 0.5 * (f + r)
    count = 0.5 * (cf + cr)
    conf = count / (count + 1.0) if count > 0.0 else 0.0
    return float(np.clip(frac * conf, 0.0, 1.0))


def profile_match(targets, wt, valid, pos, wp):
    G, na = targets.shape
    if len(pos) == 0 or na == 0:
        return np.zeros(G), np.zeros(G)
    d = np.abs(targets[:, :, None] - pos[None, None, :])
    j = np.argmin(d, axis=2)
    dmin = np.take_along_axis(d, j[:, :, None], axis=2)[:, :, 0]
    wn = wp[j]
    wt2 = np.broadcast_to(wt[None, :], targets.shape)
    ratio = np.log(np.maximum(wn, 0.05) / np.maximum(wt2, 0.05))
    sim = np.exp(-0.5 * (ratio / 0.9) ** 2)
    val = np.minimum(wt2, wn) * np.exp(-0.5 * (dmin / 0.40) ** 2) * sim
    good = valid & (dmin < 0.80)
    val = np.where(good, val, 0.0)
    den = np.sum(np.where(valid, wt2, 0.0), axis=1)
    cnt = np.sum(valid, axis=1).astype(float)
    sc = np.where(den > 1e-9, np.sum(val, axis=1) / np.maximum(den, 1e-9), 0.0)
    sc *= cnt / (cnt + 0.75)
    return sc, cnt


def support_candidates(posA, wA, posB, wB, n):
    if len(posA) == 0 or len(posB) == 0:
        return []
    if len(posA) > 36 or len(posB) > 36:
        return []
    lo = float(MARGIN)
    hi = float(n - MARGIN - 1)
    bc = (posB >= lo) & (posB <= hi)
    ac = (posA >= lo) & (posA <= hi)
    if not np.any(bc) or not np.any(ac):
        return []

    step = 0.5
    grid = np.arange(-MAXL, MAXL + 0.01, step)
    G = len(grid)

    tf = grid[:, None] + posA[None, :]
    vf = (tf >= lo) & (tf <= hi)
    wf = np.broadcast_to(wA[None, :], tf.shape)
    sf, cf = profile_match(tf, wA, vf, posB[bc], wB[bc])

    tr = posB[None, :] - grid[:, None]
    vr = (tr >= lo) & (tr <= hi)
    sr, cr = profile_match(tr, wB, vr, posA[ac], wA[ac])

    score = 0.5 * (sf + sr)
    cand = []
    for i in range(1, G - 1):
        if abs(grid[i]) > MAXL - 1.0:
            continue
        if score[i] >= score[i - 1] and score[i] >= score[i + 1] and score[i] > 0.12:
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
        if all(abs(lag - c) > 2.5 for c in out):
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
    else:
        fill = 0.0

    if fill > 0.32:
        s = dense_estimate(ca, cb, T, m, n)
        return float(np.clip(s, -MAXL, MAXL) * STEP)

    gc = global_candidates(ca, cb, m, n)
    posA, wA = line_peaks(ca, SA, sgA, m)
    posB, wB = line_peaks(cb, SB, sgB, m)

    sparse = fill < 0.22 or min(len(posA), len(posB)) < 5
    gposA, gwA, gposB, gwB = posA, wA, posB, wB
    if sparse and min(len(posA), len(posB)) < 4:
        p2, w2 = line_peaks(ca, SA, sgA, m, zth=1.65)
        p3, w3 = line_peaks(cb, SB, sgB, m, zth=1.65)
        if len(p2) >= len(posA):
            gposA, gwA = p2, w2
        if len(p3) >= len(posB):
            gposB, gwB = p3, w3

    pc = match_candidates(gposA, gwA, gposB, gwB)
    scands = support_candidates(gposA, gwA, gposB, gwB, n) if sparse else []

    cands = []
    if sparse:
        for v in scands:
            if abs(v) <= MAXL and all(abs(v - c) > 2.5 for c in cands):
                cands.append(float(v))
                if len(cands) >= 6:
                    break
    max_items = max(len(gc), len(pc))
    for j in range(max_items):
        if len(cands) >= 6:
            break
        if j < len(gc):
            v = gc[j]
            if all(abs(v - c) > 2.5 for c in cands):
                cands.append(float(v))
        if len(cands) >= 6:
            break
        if j < len(pc):
            v = pc[j]
            if all(abs(v - c) > 2.5 for c in cands):
                cands.append(float(v))
    if not cands:
        cands = [0.0]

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
        yf = (y - fval) * sw
        H = Xw.T @ Xw
        Hinv = reg_inv(H)
        rhs = Xw.T @ yf
        coef = Hinv @ rhs
        res = (y - fval) - X @ coef
        q1 = coef[6] + coef[7] * zc
        J = sign * (dfv + q1 * de1)
        Jw = J * sw
        hxd = Xw.T @ Jw
        hdd = float(Jw @ Jw)
        gd = float(Jw @ yf)
        zsol = Hinv @ hxd
        den = hdd - float(hxd @ zsol)
        num = gd - float(hxd @ coef)
        return den, num, res

    def robust_rho(r):
        a = np.abs(r)
        ac = np.minimum(a, 10.0)
        return np.where(a <= 4.0, a * a, 8.0 * ac - 16.0)

    def refine(s0):
        s = float(np.clip(s0, -MAXL, MAXL))
        rwB = np.ones(Nw)
        rwA = np.ones(Nw)
        for it in range(6):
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
        rhoB = robust_rho(rB)
        rhoA = robust_rho(rA)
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
            sup = line_support(sv, posA, wA, posB, wB, n)
            if fill < 0.14:
                sc -= 0.065 * sup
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
