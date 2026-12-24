import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
from scipy.interpolate import CubicSpline

STEP = 800.0
SMOOTH = 0.5


def noise_sigma(S):
    d1 = np.diff(S)
    d2 = S[2:] - 2.0 * S[1:-1] + S[:-2]
    a = np.median(np.abs(d1)) / (0.67448975 * np.sqrt(2.0))
    b = np.median(np.abs(d2)) / (0.67448975 * np.sqrt(6.0))
    return max(min(float(a), float(b)), 2e-4)


def coarse_prepare(S, e, x, z):
    n = len(S)
    base = percentile_filter(S, 95, size=201, mode="nearest")
    base = gaussian_filter1d(base, 60.0, mode="nearest")
    base = np.maximum(base, 1e-6)
    line = np.clip(1.0 - S / base, -1.2, 1.6)
    X = np.column_stack((np.ones(n), z, z * z, e))
    coef = np.linalg.lstsq(X, line, rcond=None)[0]
    r = line - X @ coef
    return np.clip(r, -1.2, 1.2)


def make_mask(T):
    n = len(T)
    for th in (0.999, 0.995, 0.99, 0.95, 0.90, 0.50):
        m = T >= th
        if m.sum() >= 0.35 * n:
            return m
    return np.ones(n, dtype=bool)


def refine(target, sigma, f, df, fe, dfe, e_s, T, s0, tcut):
    n = len(target)
    x = np.arange(n, dtype=float)
    z = (x - 0.5 * (n - 1)) / (0.5 * (n - 1))
    z2 = z * z
    z3 = z2 * z
    rw = np.ones(n)
    s = float(s0)
    niter = 7

    def linear_fit(sv, weights):
        u = x - sv
        valid = (u >= 2.0) & (u <= n - 3.0)
        near = np.clip(np.rint(u).astype(int), 0, n - 1)
        valid &= (T > tcut) & (T[near] > tcut)
        if valid.sum() < 80:
            return None
        uu = u[valid]
        F = f(uu)
        dF = df(uu)
        E0 = e_s[valid]
        E1 = fe(uu)
        dE1 = dfe(uu)
        M = np.empty((len(uu), 8), dtype=float)
        M[:, 0] = F
        M[:, 1] = z[valid] * F
        M[:, 2] = z2[valid] * F
        M[:, 3] = z3[valid] * F
        M[:, 4] = E0
        M[:, 5] = z[valid] * E0
        M[:, 6] = E1
        M[:, 7] = z[valid] * E1
        bw = 1.0 / np.maximum(target[valid], 0.08)
        sw = np.sqrt(bw * weights[valid])
        Mw = M * sw[:, None]
        yw = target[valid] * sw
        H = Mw.T @ Mw
        tr = max(np.trace(H) / 8.0, 1e-14)
        try:
            coef = np.linalg.solve(H + 1e-9 * tr * np.eye(8), Mw.T @ yw)
        except Exception:
            coef = np.linalg.lstsq(Mw, yw, rcond=None)[0]
        pred = M @ coef
        resid = target[valid] - pred
        r = resid * np.sqrt(bw) / sigma
        P = coef[0] + coef[1] * z[valid] + coef[2] * z2[valid] + coef[3] * z3[valid]
        Q1 = coef[6] + coef[7] * z[valid]
        ps = -(P * dF + Q1 * dE1)
        ww = bw * weights[valid]
        den = float(np.sum(ww * ps * ps))
        ds = float(np.sum(ww * resid * ps) / den) if den > 1e-14 else 0.0
        ds = float(np.clip(ds, -1.2, 1.2))
        full_rw = np.ones(n)
        full_rw[valid] = weights[valid]
        return valid, resid, r, ds, full_rw

    for it in range(niter):
        out = linear_fit(s, rw)
        if out is None:
            return s, 1e9, False
        valid, resid, r, ds, _ = out
        s += ds
        if it < 2:
            rr = np.minimum(1.0, 4.0 / np.maximum(np.abs(r), 1e-12))
        else:
            a = np.abs(r) / 5.0
            rr = np.where(a < 1.0, (1.0 - a * a) ** 2, 0.0)
        new_rw = np.ones(n)
        new_rw[valid] = rr
        if np.sum(new_rw[valid]) < 30.0:
            new_rw[valid] = np.maximum(rr, 0.02)
        rw = new_rw
        if it >= 4 and abs(ds) < 1e-4:
            break

    out = linear_fit(s, rw)
    if out is None:
        return s, 1e9, False
    valid, resid, r, ds, _ = out
    r2 = np.minimum(r * r, 36.0)
    loss = float(np.mean(r2))
    ok = np.isfinite(loss) and loss < 30.0
    return s, loss, ok


def estimate(A, B, T):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    T = np.clip(np.asarray(T, dtype=float), 0.0, 1.0)
    n = len(A)
    x = np.arange(n, dtype=float)
    z = (x - 0.5 * (n - 1)) / (0.5 * (n - 1))

    sigA = noise_sigma(A)
    sigB = noise_sigma(B)
    As = gaussian_filter1d(A, SMOOTH, mode="nearest")
    Bs = gaussian_filter1d(B, SMOOTH, mode="nearest")
    e_s = np.clip(gaussian_filter1d(1.0 - T, SMOOTH, mode="nearest"), 0.0, 1.0)
    Tuse = T

    ac = coarse_prepare(As, e_s, x, z)
    bc = coarse_prepare(Bs, e_s, x, z)
    mask = make_mask(T).astype(float)

    Nfft = 2 * n
    aa = ac * mask
    bb = bc * mask
    Fa = np.fft.rfft(aa, Nfft)
    Fb = np.fft.rfft(bb, Nfft)
    Fa2 = np.fft.rfft(aa * aa, Nfft)
    Fb2 = np.fft.rfft(bb * bb, Nfft)
    Fm = np.fft.rfft(mask, Nfft)
    Cn = np.fft.irfft(np.conj(Fa) * Fb, Nfft)
    Cea = np.fft.irfft(np.conj(Fa2) * Fm, Nfft)
    Ceb = np.fft.irfft(np.conj(Fm) * Fb2, Nfft)
    Cw = np.fft.irfft(np.conj(Fm) * Fm, Nfft)

    L = np.arange(-88, 89)
    ind = L % Nfft
    den = np.sqrt(np.maximum(Cea[ind], 0.0) * np.maximum(Ceb[ind], 0.0))
    qv = np.where(den > 1e-12, Cn[ind] / np.maximum(den, 1e-12), -1.0)
    wv = Cw[ind]

    peaks = []
    for i in range(len(L)):
        lv = qv[i - 1] if i > 0 else -np.inf
        rv = qv[i + 1] if i + 1 < len(L) else -np.inf
        if qv[i] >= lv and qv[i] >= rv and wv[i] > 0.08 * n:
            peaks.append(i)
    if not peaks:
        peaks = [int(np.argmax(qv))]
    peaks.sort(key=lambda i: qv[i], reverse=True)
    chosen = []
    for i in peaks:
        if all(abs(L[i] - L[j]) > 5 for j in chosen):
            chosen.append(i)
        if len(chosen) >= 6:
            break
    if not chosen:
        chosen = [int(np.argmax(qv))]

    fA = CubicSpline(x, As)
    fB = CubicSpline(x, Bs)
    fe = CubicSpline(x, e_s)
    dfA, dfB, dfe = fA.derivative(), fB.derivative(), fe.derivative()

    tcut = 0.10 if np.mean(T > 0.10) > 0.5 else 0.0
    results = []
    for ip in chosen:
        s0 = float(L[ip])
        sf, lf, okf = refine(Bs, sigB, fA, dfA, fe, dfe, e_s, Tuse, s0, tcut)
        dr, lr, okr = refine(As, sigA, fB, dfB, fe, dfe, e_s, Tuse, -s0, tcut)
        sr = -dr
        if okf and okr:
            dd = abs(sf - sr)
            if dd <= 0.6:
                est = 0.5 * (sf + sr)
                score = 0.5 * (lf + lr) + 0.8 * dd * dd
            elif lf <= lr:
                est = sf
                score = 2.0 * lf + 0.5 * dd
            else:
                est = sr
                score = 2.0 * lr + 0.5 * dd
        elif okf:
            est, score = sf, lf + 3.0
        elif okr:
            est, score = sr, lr + 3.0
        else:
            continue
        score -= 0.15 * float(qv[ip])
        results.append((score, est))

    if not results:
        ip = int(np.argmax(qv))
        return float(L[ip] * STEP)

    results.sort(key=lambda t: t[0])
    return float(results[0][1] * STEP)
