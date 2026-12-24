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
    qs = gaussian_filter1d(q, 0.4, mode="nearest")
    d2 = qs[2:] - 2.0 * qs[1:-1] + qs[:-2]
    w = np.sqrt(np.maximum(S[1:-1], 0.05))
    sg = np.median(np.abs(d2 * w)) / (0.67448975 * np.sqrt(6.0))
    sg = max(float(sg), 0.0015)
    return qs, S, sg


def atmosphere(T):
    Tc = np.clip(np.asarray(T, dtype=float), 0.03, 1.0)
    e = -np.log(Tc)
    e = gaussian_filter1d(e, 0.3, mode="nearest")
    return np.clip(e, 0.0, 3.5)


def lin_solve(H, g):
    tr = max(float(np.trace(H)) / H.shape[0], 1e-14)
    try:
        return np.linalg.solve(H + 1e-9 * tr * np.eye(H.shape[0]), g)
    except Exception:
        return np.linalg.lstsq(H + 1e-9 * tr * np.eye(H.shape[0]), g, rcond=None)[0]


def coarse_signal(q, S, sg, e, z):
    n = len(q)
    X = np.column_stack((np.ones(n), z, z * z, z * z * z, e, z * e))
    bw = np.clip(S, 0.05, 4.0)
    rw = np.ones(n)
    coef = np.zeros(6)
    for _ in range(3):
        sw = np.sqrt(bw * rw)
        Xw = X * sw[:, None]
        H = Xw.T @ Xw
        g = Xw.T @ (q * sw)
        coef = lin_solve(H, g)
        res = q - X @ coef
        r = res * np.sqrt(bw) / sg
        rw = 1.0 / (1.0 + (r / 4.0) ** 2)
    return np.clip(res, -0.4, 2.2)


def norm_corr(ca, cb, mask):
    n = len(ca)
    N = 2 * n
    m = mask.astype(float)
    aa = ca * m
    bb = cb * m
    sm = max(float(m.sum()), 1.0)
    aa -= aa.sum() / sm
    bb -= bb.sum() / sm
    Fa = np.fft.rfft(aa, N)
    Fb = np.fft.rfft(bb, N)
    Fa2 = np.fft.rfft(aa * aa, N)
    Fb2 = np.fft.rfft(bb * bb, N)
    Fm = np.fft.rfft(m, N)
    Cn = np.fft.irfft(np.conj(Fa) * Fb, N)
    Cea = np.fft.irfft(np.conj(Fa2) * Fm, N)
    Ceb = np.fft.irfft(np.conj(Fm) * Fb2, N)
    Cw = np.fft.irfft(np.conj(Fm) * Fm, N)
    L = np.arange(-MAXL, MAXL + 1)
    ind = L % N
    den = np.sqrt(np.maximum(Cea[ind], 0.0) * np.maximum(Ceb[ind], 0.0))
    qv = np.where(den > 1e-12, Cn[ind] / np.maximum(den, 1e-12), -1.0)
    return L, qv, Cw[ind]


def estimate(A, B, T):
    n = len(A)
    x = np.arange(n, dtype=float)
    z = (x - 0.5 * (n - 1)) / (0.5 * (n - 1))
    e = atmosphere(T)

    qA, SA, sgA = prepare(A)
    qB, SB, sgB = prepare(B)

    # Stationary atmospheric structure and low-order continuum are removed
    # separately from each spectrum before the coarse search.
    ca = coarse_signal(qA, SA, sgA, e, z)
    cb = coarse_signal(qB, SB, sgB, e, z)
    mask = (e < 0.7).astype(float)
    if mask.sum() < 0.3 * n:
        mask = np.ones(n)

    all_peaks = []
    for sm in (0.0, 1.3):
        if sm > 0:
            aa = gaussian_filter1d(ca, sm, mode="nearest")
            bb = gaussian_filter1d(cb, sm, mode="nearest")
        else:
            aa, bb = ca, cb
        L, qv, wv = norm_corr(aa, bb, mask)
        for i in range(len(L)):
            if wv[i] < 0.12 * n:
                continue
            left = qv[i - 1] if i > 0 else -np.inf
            right = qv[i + 1] if i + 1 < len(L) else -np.inf
            if qv[i] >= left and qv[i] >= right:
                all_peaks.append((float(qv[i]), int(L[i])))

    if not all_peaks:
        L, qv, wv = norm_corr(ca, cb, mask)
        i = int(np.clip(np.argmax(qv), 0, len(qv) - 1))
        s = float(L[i])
        return s * STEP

    all_peaks.sort(reverse=True)
    chosen = []
    for sc, l in all_peaks:
        if all(abs(l - c) > 4 for c in chosen):
            chosen.append(l)
        if len(chosen) >= 5:
            break
    if not chosen:
        chosen = [all_peaks[0][1]]

    fA = CubicSpline(x, qA)
    fB = CubicSpline(x, qB)
    dA = fA.derivative()
    dB = fB.derivative()
    fE = CubicSpline(x, e)
    dE = fE.derivative()

    xc = np.arange(MARGIN, n - MARGIN, dtype=float)
    zc = (xc - 0.5 * (n - 1)) / (0.5 * (n - 1))
    one = np.ones_like(xc)
    zc2 = zc * zc
    zc3 = zc2 * zc
    e0 = e[MARGIN:n - MARGIN]
    e0z = e0 * zc

    bwB = np.clip(SB[MARGIN:n - MARGIN], 0.05, 4.0)
    bwA = np.clip(SA[MARGIN:n - MARGIN], 0.05, 4.0)
    yB = qB[MARGIN:n - MARGIN]
    yA = qA[MARGIN:n - MARGIN]
    Nw = len(xc)

    def block(y, f, df, e1, de, bw, rw, sign):
        X = np.column_stack((one, zc, zc2, zc3, e0, e0z, e1, zc * e1))
        sw = np.sqrt(bw * rw)
        Xw = X * sw[:, None]
        H = Xw.T @ Xw
        yf = (y - f) * sw
        g = Xw.T @ yf
        coef = lin_solve(H, g)
        res = (y - f) - X @ coef
        q1 = coef[6] + coef[7] * zc
        J = sign * (df + q1 * de)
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

            dBv, numB, resB = block(yB, f1, df1, e1f, de1f, bwB, rwB, -1.0)
            dAv, numA, resA = block(yA, f2, df2, e1r, de1r, bwA, rwA, +1.0)
            den = dBv + dAv
            num = numB + numA
            ds = 0.0
            if np.isfinite(den) and den > 1e-10 and np.isfinite(num):
                ds = float(np.clip(num / den, -1.2, 1.2))
            s = float(np.clip(s + ds, -MAXL, MAXL))

            rB = resB * np.sqrt(bwB) / sgB
            rA = resA * np.sqrt(bwA) / sgA
            rwB = 1.0 / (1.0 + (rB / 3.5) ** 2)
            rwA = 1.0 / (1.0 + (rA / 3.5) ** 2)
            if it >= 2 and abs(ds) < 3e-4:
                break

        uf = xc - s
        ur = xc + s
        f1 = fA(uf); df1 = dA(uf); e1f = fE(uf); de1f = dE(uf)
        f2 = fB(ur); df2 = dB(ur); e1r = fE(ur); de1r = dE(ur)
        _, _, resB = block(yB, f1, df1, e1f, de1f, bwB, rwB, -1.0)
        _, _, resA = block(yA, f2, df2, e1r, de1r, bwA, rwA, +1.0)

        rB = resB * np.sqrt(bwB) / sgB
        rA = resA * np.sqrt(bwA) / sgA
        c = 4.0
        aB = np.abs(rB)
        aA = np.abs(rA)
        rhoB = np.where(aB <= c, rB * rB, 2.0 * c * aB - c * c)
        rhoA = np.where(aA <= c, rA * rA, 2.0 * c * aA - c * c)
        score = 0.5 * (float(np.mean(rhoB)) + float(np.mean(rhoA)))
        drift = abs(s - s0)
        if drift > 3.0:
            score += 4.0 * (drift - 3.0) ** 2
        if abs(s) >= MAXL - 0.5:
            score += 12.0
        return score, s

    best_score = np.inf
    best_s = float(chosen[0])
    for l in chosen:
        sc, s = refine(float(l))
        if sc < best_score:
            best_score = sc
            best_s = s

    return float(best_s * STEP)
