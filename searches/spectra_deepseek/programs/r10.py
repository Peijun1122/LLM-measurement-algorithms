import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
from scipy.interpolate import CubicSpline

STEP = 800.0
MAXL = 88.0
MARGIN = 94


def tweight(tv):
    return np.clip((tv - 0.15) / 0.65, 0.12, 1.0)


def atmosphere(T):
    Tc = np.clip(np.asarray(T, dtype=float), 0.03, 1.0)
    e = np.clip(-np.log(Tc), 0.0, 3.5)
    return gaussian_filter1d(e, 0.3, mode="nearest")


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
        H = Xw.T @ Xw
        tr = max(float(np.trace(H)) / 6.0, 1e-14)
        try:
            coef = np.linalg.solve(H + 1e-9 * tr * np.eye(6), Xw.T @ (q * sw))
        except Exception:
            coef = np.linalg.lstsq(H + 1e-9 * tr * np.eye(6), Xw.T @ (q * sw), rcond=None)[0]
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


def scan_lags(ca, cb, SA, SB, e, T, sgA, sgB):
    n = len(ca)
    xci = np.arange(MARGIN, n - MARGIN, dtype=int)
    Nw = len(xci)
    lags = np.arange(-int(MAXL), int(MAXL) + 1, dtype=int)
    K = len(lags)
    idx = xci[None, :] - lags[:, None]

    Aseg = ca[idx]
    S1 = SA[idx]
    T1 = T[idx]
    e1 = e[idx]
    Bseg = cb[MARGIN:n - MARGIN]
    S2 = SB[MARGIN:n - MARGIN]
    T2 = T[MARGIN:n - MARGIN]
    e0 = e[MARGIN:n - MARGIN]

    z = (xci.astype(float) - 0.5 * (n - 1)) / (0.5 * (n - 1))
    z2 = z * z
    z3 = z2 * z

    wm = tweight(T2)[None, :] * tweight(T1)
    bw = S1 * S2[None, :] / np.maximum(S1 + S2[None, :], 1e-6)
    bw = np.clip(bw, 0.03, 4.0)
    w = np.maximum(bw * wm, 1e-12)
    sw = np.sqrt(w)

    X = np.empty((K, Nw, 6), dtype=float)
    X[:, :, 0] = 1.0
    X[:, :, 1] = z[None, :]
    X[:, :, 2] = z2[None, :]
    X[:, :, 3] = z3[None, :]
    X[:, :, 4] = e0[None, :]
    X[:, :, 5] = e1

    y = Bseg[None, :] - Aseg
    Xw = X * sw[:, :, None]
    yw = y * sw

    G = np.matmul(np.swapaxes(Xw, 1, 2), Xw)
    tr = np.trace(G, axis1=1, axis2=2) / 6.0
    eps = np.maximum(tr, 1e-12) * 1e-7
    G = G + eps[:, None, None] * np.eye(6)[None, :, :]
    h = np.matmul(np.swapaxes(Xw, 1, 2), yw[:, :, None])[:, :, 0]
    try:
        coef = np.linalg.solve(G, h[:, :, None])[:, :, 0]
    except Exception:
        coef = np.zeros((K, 6), dtype=float)
        for k in range(K):
            coef[k] = np.linalg.lstsq(G[k], h[k], rcond=None)[0]

    fit = np.matmul(X, coef[:, :, None])[:, :, 0]
    res = y - fit
    sg_eff = max(float(np.sqrt(sgA * sgA + sgB * sgB)), 0.002)
    r = res * sw / sg_eff
    c = 3.5
    ar = np.abs(r)
    rho = np.where(ar <= c, r * r, 2.0 * c * ar - c * c)
    den = np.maximum(np.sum(wm, axis=1), 1e-9)
    score = np.sum(wm * rho, axis=1) / den
    return lags, score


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


def profile_peaks(L, qv, wv, n, topn=2, sep=4.0):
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

    lags, scan = scan_lags(ca, cb, SA, SB, e, T, sgA, sgB)
    sm = gaussian_filter1d(scan, 0.80, mode="nearest")
    loc = []
    for i in range(len(sm)):
        lv = sm[i - 1] if i > 0 else np.inf
        rv = sm[i + 1] if i + 1 < len(sm) else np.inf
        if sm[i] <= lv and sm[i] <= rv:
            loc.append((float(sm[i]), float(lags[i])))
    if not loc:
        loc = [(float(sm[int(np.argmin(sm))]), float(lags[int(np.argmin(sm))]))]
    loc.sort()
    scan_c = []
    for _, lag in loc:
        if all(abs(lag - c) > 3.0 for c in scan_c):
            scan_c.append(lag)
        if len(scan_c) >= 5:
            break

    # One auxiliary masked correlation peak in case scan is very flat.
    ccf_lag = None
    try:
        m = make_mask(T)
        aa = gaussian_filter1d(ca, 0.8, mode="nearest")
        bb = gaussian_filter1d(cb, 0.8, mode="nearest")
        L, qv, wv = norm_corr(aa, bb, m, int(MAXL))
        pk = profile_peaks(L, qv, wv, n, topn=1, sep=4.0)
        if pk:
            ccf_lag = float(pk[0][1])
    except Exception:
        ccf_lag = None

    cands = scan_c[:4]
    if ccf_lag is not None and all(abs(ccf_lag - c) > 2.5 for c in cands):
        cands.append(float(np.clip(ccf_lag, -MAXL, MAXL)))
    for v in scan_c:
        if len(cands) >= 5:
            break
        if all(abs(v - c) > 2.5 for c in cands):
            cands.append(v)
    if not cands:
        cands = [0.0]

    fA = CubicSpline(x, ca)
    fB = CubicSpline(x, cb)
    fE = CubicSpline(x, e)
    dA = fA.derivative()
    dB = fB.derivative()
    dE = fE.derivative()

    xc = np.arange(MARGIN, n - MARGIN, dtype=float)
    sl = slice(MARGIN, n - MARGIN)
    zc = (xc - 0.5 * (n - 1)) / (0.5 * (n - 1))
    zc2 = zc * zc
    zc3 = zc2 * zc
    one = np.ones_like(xc)
    e0 = e[sl]
    e0z = e0 * zc
    yB = cb[sl]
    yA = ca[sl]
    bwB = np.clip(SB[sl], 0.05, 4.0)
    bwA = np.clip(SA[sl], 0.05, 4.0)
    Nw = len(xc)
    wm0 = tweight(T[sl])

    def lin_solve(H, g):
        trv = max(float(np.trace(H)) / 8.0, 1e-14)
        HH = H + 1e-9 * trv * np.eye(8)
        try:
            return np.linalg.solve(HH, g)
        except Exception:
            return np.linalg.lstsq(HH, g, rcond=None)[0]

    def block_eval(y, fval, dfv, e1, de1, bw, rw, wm, sign):
        sw = np.sqrt(np.maximum(bw * rw * wm, 1e-12))
        X = np.column_stack((one, zc, zc2, zc3, e0, e0z, e1, zc * e1))
        Xw = X * sw[:, None]
        yf = (y - fval) * sw
        H = Xw.T @ Xw
        coef = lin_solve(H, Xw.T @ yf)
        res = (y - fval) - X @ coef
        q1 = coef[6] + coef[7] * zc
        J = sign * (dfv + q1 * de1)
        Jw = J * sw
        hxd = Xw.T @ Jw
        hdd = float(Jw @ Jw)
        gd = float(Jw @ yf)
        hinv_h = lin_solve(H, hxd)
        den = hdd - float(hxd @ hinv_h)
        num = gd - float(hxd @ coef)
        return den, num, res

    def refine(s0):
        s = float(np.clip(s0, -MAXL, MAXL))
        rwB = np.ones(Nw)
        rwA = np.ones(Nw)
        for it in range(4):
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
        if np.isfinite(sc) and sc < best_score:
            best_score = sc
            best_s = sv

    return float(np.clip(best_s, -MAXL, MAXL) * STEP)
