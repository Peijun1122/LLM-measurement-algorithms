import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
from scipy.interpolate import CubicSpline

STEP = 800.0
MAXL = 88
CLIP_HUBER = 5.0


def solve_ridge(H, g, ridge=1e-8):
    n = H.shape[0]
    tr = max(float(np.trace(H)) / n, 1e-12)
    try:
        return np.linalg.solve(H + ridge * tr * np.eye(n), g)
    except Exception:
        return np.linalg.lstsq(H + ridge * tr * np.eye(n), g, rcond=None)[0]


def prepare(S, T):
    S = np.asarray(S, dtype=float)
    n = len(S)
    x = np.arange(n, dtype=float)
    z = (x - 0.5 * (n - 1)) / (0.5 * (n - 1))

    g = T >= 0.985
    if g.sum() < 0.55 * n:
        g = T >= 0.95
    if g.sum() < 0.35 * n:
        g = T >= 0.85
    if g.sum() < 20:
        g = np.ones(n, dtype=bool)

    Sf = np.interp(x, x[g], S[g])
    w = min(201, 2 * (n // 2) - 1)
    w = max(w, 31)
    base = percentile_filter(Sf, 95, size=w, mode="nearest")
    base = gaussian_filter1d(base, max(w / 3.0, 8.0), mode="nearest")
    base = np.maximum(base, 0.05)

    q = 1.0 - S / base
    q = np.clip(q, -0.6, 2.5)

    e = -np.log(np.clip(T, 0.03, 1.0))
    e = gaussian_filter1d(np.clip(e, 0.0, 3.5), 0.25, mode="nearest")

    # Estimate and remove the stationary atmospheric profile.
    good = n * (T >= 0.985)
    if good.sum() < 0.25 * n:
        good = T >= 0.95
    if good.sum() < 20:
        good = np.ones(n, dtype=bool)

    X = np.column_stack((np.ones(n), z, z * z, z * z * z))
    iw = 1.0 / np.clip(S, 0.15, 4.0)
    rw = np.ones(n)
    coef = np.zeros(4)
    idx = good
    for it in range(3):
        sw = np.sqrt(iw[idx] * rw[idx])
        Xw = X[idx] * sw[:, None]
        H = Xw.T @ Xw
        rhs = Xw.T @ (q[idx] * sw)
        coef = solve_ridge(H, rhs)
        pred = X[idx] @ coef
        r = (q[idx] - pred) * np.sqrt(iw[idx])
        sg = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-3
        rw[idx] = 1.0 / (1.0 + (r / (3.5 * sg)) ** 2)

    poly = X @ coef
    sel = e > 0.05
    if sel.sum() >= 6:
        ratio = (q[sel] - poly[sel]) / e[sel]
        ratio = ratio[np.isfinite(ratio)]
        if len(ratio) >= 6:
            a = float(np.median(ratio))
            a = float(np.clip(a, -0.1, 1.5))
            q = q - a * e

    mt = np.clip((T - 0.94) / 0.04, 0.0, 1.0)
    if (mt > 0.1).sum() < 0.45 * n:
        mt = np.clip((T - 0.86) / 0.08, 0.0, 1.0)
    if (mt > 0.1).sum() < 0.25 * n:
        mt = np.ones(n)

    return q, S, mt, e


def norm_corr(a, b, m, maxlag):
    n = len(a)
    N = 2 * n
    sel = m > 0.25
    if sel.sum() < 10:
        sel = np.ones(n, dtype=bool)
    aa = a - np.mean(a[sel])
    bb = b - np.mean(b[sel])
    aa = aa * m
    bb = bb * m
    mf = m.astype(float)

    Fa = np.fft.rfft(aa, N)
    Fb = np.fft.rfft(bb, N)
    Fa2 = np.fft.rfft(aa * aa, N)
    Fb2 = np.fft.rfft(bb * bb, N)
    Fm = np.fft.rfft(mf, N)

    Cn = np.fft.irfft(np.conj(Fa) * Fb, N)
    Cea = np.fft.irfft(np.conj(Fa2) * Fm, N)
    Ceb = np.fft.irfft(np.conj(Fm) * Fb2, N)
    Cw = np.fft.irfft(np.conj(Fm) * Fm, N)

    L = np.arange(-maxlag, maxlag + 1, dtype=int)
    ind = L % N
    den = np.sqrt(np.maximum(Cea[ind], 0.0) * np.maximum(Ceb[ind], 0.0))
    qv = np.where(den > 1e-12, Cn[ind] / np.maximum(den, 1e-12), -1.0)
    wv = Cw[ind]
    return L, qv, wv


def refine_shift(y, Sy, mt_y, f, df, mt_full, x, xc, zc, s0, maxlag):
    n = len(y)
    Nw = len(xc)
    iw_y = 1.0 / np.clip(Sy[xc], 0.15, 4.0)
    mt_yc = mt_y[xc]
    rw = np.ones(Nw)
    s = float(np.clip(s0, -maxlag - 2.0, maxlag + 2.0))
    alpha0 = 1.0

    def current_fit(sv, weights, do_step):
        u = xc - sv
        valid = (u >= 1.0) & (u <= n - 2.0)
        ms = np.interp(u, x, mt_full, left=0.0, right=0.0)
        base = iw_y * mt_yc * ms
        ok = valid & (base > 1e-4)
        if ok.sum() < 60:
            return None

        uu = u[ok]
        ff = f(uu)
        dff = df(uu)
        X = np.empty((len(uu), 4), dtype=float)
        X[:, 0] = 1.0
        X[:, 1] = zc[ok]
        X[:, 2] = zc[ok] * zc[ok]
        X[:, 3] = ff
        J = -alpha0 * dff

        sw = np.sqrt(base[ok] * weights[ok])
        Xw = X * sw[:, None]
        yw = y[xc][ok] * sw

        if do_step:
            M = np.column_stack((Xw, J * sw))
            H = M.T @ M
            g = M.T @ yw
            H[3, 3] += 0.35
            g[3] += 0.35
            H[4, 4] += 1e-6
            sol = solve_ridge(H, g)
            coef = sol[:4]
            ds = float(np.clip(sol[4], -1.0, 1.0))
        else:
            H = Xw.T @ Xw
            g = Xw.T @ yw
            H[3, 3] += 0.35
            g[3] += 0.35
            coef = solve_ridge(H, g)
            ds = 0.0

        pred = X @ coef
        resid = y[xc][ok] - pred
        rw_white = resid * np.sqrt(iw_y[ok])
        alpha = float(coef[3])
        return ok, resid, rw_white, alpha, ds

    for it in range(7):
        out = current_fit(s, rw, True)
        if out is None:
            return s, 1e9, False, 0.0
        ok, resid, rr, alpha, ds = out
        if it >= 2:
            new_rw = np.ones(Nw)
            ca = np.abs(rr) / 4.0
            new_rw[ok] = 1.0 / (1.0 + ca * ca)
            if np.sum(new_rw[ok]) < 25.0:
                new_rw[ok] = np.maximum(new_rw[ok], 0.02)
            rw = new_rw
        alpha0 = float(np.clip(alpha, 0.0, 2.5))
        s = float(np.clip(s + ds, -maxlag - 2.0, maxlag + 2.0))
        if it >= 3 and abs(ds) < 2e-4:
            break

    out = current_fit(s, rw, False)
    if out is None:
        return s, 1e9, False, 0.0
    ok, resid, rr, alpha, _ = out
    ar = np.abs(rr)
    c = CLIP_HUBER
    rho = np.where(ar <= c, rr * rr, 2.0 * c * ar - c * c)
    loss = float(np.mean(rho)) + 0.08 * (alpha - 1.0) ** 2
    good = np.isfinite(loss) and (ok.sum() >= 60) and np.isfinite(s)
    return s, loss, good, float(alpha)


def estimate(A, B, T):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    T = np.clip(np.asarray(T, dtype=float), 0.0, 1.0)
    n = len(A)
    x = np.arange(n, dtype=float)
    maxlag = int(min(MAXL, max(10, n // 2 - 95)))
    margin = maxlag + 5
    if n - 2 * margin < 80:
        margin = max(5, (n - 80) // 2)
    xc = np.arange(margin, n - margin, dtype=float)
    zc = (xc - 0.5 * (n - 1)) / (0.5 * (n - 1))

    qA, SA, mtA, e = prepare(A, T)
    qB, SB, mtB, _ = prepare(B, T)

    # Line filling is a robust detector of dense molecular/dwarf spectra.
    qdA = gaussian_filter1d(qA, 0.8, mode="nearest")
    qdB = gaussian_filter1d(qB, 0.8, mode="nearest")
    fracA = float(np.mean(qdA[mtA > 0.3] > 0.07)) if (mtA > 0.3).sum() > 20 else 0.0
    fracB = float(np.mean(qdB[mtB > 0.3] > 0.07)) if (mtB > 0.3).sum() > 20 else 0.0
    dense_frac = 0.5 * (fracA + fracB)

    m = (mtA > 0.25) & (mtB > 0.25)
    if m.sum() < 0.45 * n:
        m = mtA > 0.12
    if m.sum() < 0.30 * n:
        m = np.ones(n, dtype=bool)
    mm = m.astype(float)

    taper = np.hanning(n) ** 0.25
    selm = mm > 0.5
    meanA = np.mean(qA[selm])
    meanB = np.mean(qB[selm])
    a0 = (qA - meanA) * taper
    b0 = (qB - meanB) * taper

    L, qv0, wv0 = norm_corr(a0, b0, mm, maxlag)
    all_peaks = []
    best_at = {}

    def add_peaks(qv, wv, tag):
        for i in range(1, len(L) - 1):
            if wv[i] < 0.12 * n:
                continue
            if qv[i] >= qv[i - 1] and qv[i] >= qv[i + 1]:
                lag = int(L[i])
                all_peaks.append((float(qv[i]), lag))
                if lag not in best_at or qv[i] > best_at[lag]:
                    best_at[lag] = float(qv[i])

    add_peaks(qv0, wv0, 0.0)

    for sm in (0.8, 1.7):
        aa = gaussian_filter1d(a0, sm, mode="nearest")
        bb = gaussian_filter1d(b0, sm, mode="nearest")
        _, qvs, wvs = norm_corr(aa, bb, mm, maxlag)
        add_peaks(qvs, wvs, sm)

    if not all_peaks:
        all_peaks = [(float(np.max(qv0)), int(L[int(np.argmax(qv0))]))]

    all_peaks.sort(reverse=True)
    chosen = []
    for sc, lag in all_peaks:
        if all(abs(lag - c) > 4 for c in chosen):
            chosen.append(lag)
        if len(chosen) >= 5:
            break

    def parabolic_at_lag(lag):
        idx = int(np.where(L == lag)[0][0])
        if idx <= 0 or idx >= len(L) - 1:
            return float(lag)
        yl, y0, yr = qv0[idx - 1], qv0[idx], qv0[idx + 1]
        d = yl - 2.0 * y0 + yr
        if d < -1e-11:
            off = 0.5 * (yl - yr) / d
            off = float(np.clip(off, -0.9, 0.9))
            return float(lag) + off
        return float(lag)

    # Dense spectra: plain CCF peak interpolation is robust and was consistently superior.
    i0 = int(np.argmax(qv0))
    dense_lag0 = int(L[i0])
    dense_est = parabolic_at_lag(dense_lag0)

    if dense_frac > 0.38:
        return float(np.clip(dense_est, -maxlag - 2.0, maxlag + 2.0) * STEP)

    fA = CubicSpline(x, qA)
    fB = CubicSpline(x, qB)
    dfA = fA.derivative()
    dfB = fB.derivative()

    best_score = np.inf
    best_est = dense_est
    for lag in chosen:
        idxc = int(np.where(L == lag)[0][0])
        yl = qv0[idxc - 1] if idxc > 0 else qv0[idxc]
        y0 = qv0[idxc]
        yr = qv0[idxc + 1] if idxc + 1 < len(qv0) else qv0[idxc]
        d = yl - 2.0 * y0 + yr
        off = 0.0
        if d < -1e-11:
            off = float(np.clip(0.5 * (yl - yr) / d, -0.8, 0.8))
        s0 = float(lag) + off

        sf, lf, okf, af = refine_shift(qB, SB, mtB, fA, dfA, mtA, x, xc, zc, s0, maxlag)
        dr, lr, okr, ar = refine_shift(qA, SA, mtA, fB, dfB, mtB, x, xc, zc, -s0, maxlag)
        sr = -dr

        if okf and okr:
            diff = abs(sf - sr)
            if diff <= 1.0:
                est = 0.5 * (sf + sr)
                score = 0.5 * (lf + lr) + 0.30 * diff * diff
            elif lf <= lr:
                est = sf
                score = lf + 0.35 + 0.45 * diff
            else:
                est = sr
                score = lr + 0.35 + 0.45 * diff
        elif okf:
            est = sf
            score = lf + 0.60
        elif okr:
            est = sr
            score = lr + 0.60
        else:
            continue

        drift = abs(est - s0)
        if drift > 2.5:
            score += 0.35 * (drift - 2.5) ** 2
        peak_corr = best_at.get(lag, float(qv0[idxc]))
        score -= 0.22 * float(np.clip(peak_corr, -0.2, 1.0))

        if np.isfinite(score) and score < best_score:
            best_score = score
            best_est = est

    # If the two very different families agree, use their average for extra stability.
    if np.isfinite(best_score) and abs(best_est - dense_est) <= 1.5:
        best_est = 0.65 * best_est + 0.35 * dense_est

    return float(np.clip(best_est, -maxlag - 2.0, maxlag + 2.0) * STEP)
