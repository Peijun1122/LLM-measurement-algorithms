import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d, binary_erosion
from scipy.interpolate import CubicSpline

STEP = 800.0


def make_mask(T):
    n = len(T)
    for th in (0.999, 0.995, 0.99, 0.98, 0.95, 0.90, 0.80, 0.50):
        m = T >= th
        if m.sum() >= 0.35 * n:
            return m
    return np.ones(n, dtype=bool)


def prepare(S, mask):
    n = len(S)
    idx = np.flatnonzero(mask)
    if len(idx) < 4:
        idx = np.arange(n)
        mask = np.ones(n, dtype=bool)
    Sfill = np.interp(np.arange(n, dtype=float), idx.astype(float), S[idx])
    base = percentile_filter(Sfill, 95, size=201, mode="nearest")
    base = gaussian_filter1d(base, 60.0, mode="nearest")
    base = np.maximum(base, 1e-6)
    line = 1.0 - S / base
    line = np.clip(line, -1.5, 3.0)
    line = line - np.mean(line[mask])
    return line, mask


def refine(target, S_target, target_mask, template_S, f, df, xv, keep, s0):
    n = len(target)
    x = np.arange(n, dtype=float)
    z = (x - 0.5 * n) / (0.5 * n)
    S_tv = template_S[np.rint(xv).astype(int)]
    rw = np.ones(n)
    s = float(s0)
    c, d0, d1 = 1.0, 0.0, 0.0
    ok = True

    for it in range(7):
        u = x - s
        near = np.rint(u).astype(int)
        inrange = (u >= xv[0]) & (u <= xv[-1]) & (near >= 0) & (near < n)
        near = np.clip(near, 0, n - 1)
        valid = target_mask & inrange & keep[near]
        nv = int(valid.sum())
        if nv < 20:
            return s, c, 1e9, False

        uu = u[valid]
        t = f(uu)
        dt = -df(uu)
        y = target[valid]
        St = np.interp(uu, xv, S_tv)
        var = np.maximum(S_target[valid] + St, 0.05)
        base = 1.0 / var
        sw = np.sqrt(base * rw[valid])

        M = np.empty((nv, 4), dtype=float)
        M[:, 0] = t
        M[:, 1] = 1.0
        M[:, 2] = z[valid]
        M[:, 3] = c * dt

        Mw = M * sw[:, None]
        yw = y * sw
        H = Mw.T @ Mw
        rhs = Mw.T @ yw
        tr = max(np.trace(H) / 4.0, 1e-12)
        try:
            coef = np.linalg.solve(H + 1e-10 * tr * np.eye(4), rhs)
        except Exception:
            coef = np.linalg.lstsq(Mw, yw, rcond=None)[0]

        if not np.all(np.isfinite(coef)):
            ok = False
            break

        cnew, d0n, d1n, ds = coef
        ds = float(np.clip(ds, -1.0, 1.0))
        pred = M @ coef
        rr = (y - pred) * np.sqrt(base)

        if it >= 2:
            med = np.median(rr)
            sig = 1.4826 * np.median(np.abs(rr - med))
            sig = max(float(sig), 1e-4)
            zr = np.abs(rr) / sig
            newrw = np.ones(n)
            newrw[valid] = 1.0 / (1.0 + (zr / 3.0) ** 2)
            rw = newrw

        s += ds
        c = float(np.clip(cnew, -10.0, 10.0))
        d0, d1 = float(d0n), float(d1n)
        if abs(ds) < 2e-4 and it >= 3:
            break

    u = x - s
    near = np.rint(u).astype(int)
    inrange = (u >= xv[0]) & (u <= xv[-1]) & (near >= 0) & (near < n)
    near = np.clip(near, 0, n - 1)
    valid = target_mask & inrange & keep[near]
    nv = int(valid.sum())
    if nv < 20:
        return s, c, 1e9, False

    uu = u[valid]
    t = f(uu)
    St = np.interp(uu, xv, S_tv)
    var = np.maximum(S_target[valid] + St, 0.05)
    pred = c * t + d0 + d1 * z[valid]
    rstd = (target[valid] - pred) / np.sqrt(var)
    sq = np.sort(rstd * rstd)
    cut = max(1, int(0.95 * len(sq)))
    cap = sq[min(cut - 1, len(sq) - 1)]
    if cut < len(sq):
        sq[cut:] = cap
    score = float(np.mean(sq))
    ok = ok and (c > 0.03) and (abs(s - s0) < 3.0)
    return s, c, score, ok


def estimate(A, B, T):
    T = np.asarray(T, dtype=float)
    mask = make_mask(T)
    a, mask = prepare(np.asarray(A, dtype=float), mask)
    b, _ = prepare(np.asarray(B, dtype=float), mask)
    n = len(a)
    xv = np.flatnonzero(mask).astype(float)

    if len(xv) < 8:
        a0 = A - np.mean(A)
        b0 = B - np.mean(B)
        c = np.fft.irfft(np.conj(np.fft.rfft(a0, 2 * n)) * np.fft.rfft(b0, 2 * n), 2 * n)
        L = np.arange(-85, 86)
        return float(L[c[L % (2 * n)].argmax()] * STEP)

    fA = CubicSpline(xv, a[mask])
    fB = CubicSpline(xv, b[mask])
    dfA = fA.derivative()
    dfB = fB.derivative()
    keep = binary_erosion(mask, structure=np.ones(5, dtype=bool), border_value=0)

    mf = mask.astype(float)
    Nfft = 2 * n
    aa = a * mf
    bb = b * mf
    Fa = np.fft.rfft(aa, Nfft)
    Fb = np.fft.rfft(bb, Nfft)
    Fa2 = np.fft.rfft(aa * aa, Nfft)
    Fb2 = np.fft.rfft(bb * bb, Nfft)
    Fm = np.fft.rfft(mf, Nfft)

    Cn = np.fft.irfft(np.conj(Fa) * Fb, Nfft)
    Cea = np.fft.irfft(np.conj(Fa2) * Fm, Nfft)
    Ceb = np.fft.irfft(np.conj(Fm) * Fb2, Nfft)
    Cw = np.fft.irfft(np.conj(Fm) * Fm, Nfft)

    L = np.arange(-85, 86)
    ind = L % Nfft
    den = np.sqrt(np.maximum(Cea[ind], 0.0) * np.maximum(Ceb[ind], 0.0))
    qv = Cn[ind] / np.maximum(den, 1e-12)
    wv = Cw[ind]

    peaks = []
    for i in range(len(L)):
        left = qv[i - 1] if i > 0 else -np.inf
        right = qv[i + 1] if i + 1 < len(L) else -np.inf
        if qv[i] >= left and qv[i] >= right and wv[i] > 0.08 * n:
            peaks.append(i)
    if not peaks:
        peaks = [int(np.argmax(qv))]

    peaks.sort(key=lambda i: qv[i], reverse=True)
    chosen = []
    for i in peaks:
        if all(abs(L[i] - L[j]) > 6 for j in chosen):
            chosen.append(i)
        if len(chosen) >= 3:
            break

    cands = []
    for ip in chosen:
        s0 = float(L[ip])
        sf, cf, scf, okf = refine(b, B, mask, A, fA, dfA, xv, keep, s0)
        dr, cr, scr, okr = refine(a, A, mask, B, fB, dfB, xv, keep, -s0)
        sr = -dr

        if okf and okr:
            if abs(sf - sr) <= 0.6:
                sc_est = 0.5 * (sf + sr)
                score = 0.5 * (scf + scr)
            elif scf <= scr:
                sc_est, score = sf, scf
            else:
                sc_est, score = sr, scr
            cands.append((sc_est, score, qv[ip]))
        elif okf:
            cands.append((sf, scf, qv[ip]))
        elif okr:
            cands.append((sr, scr, qv[ip]))

    if not cands:
        ip = int(np.argmax(qv))
        return float(L[ip] * STEP)

    smin = min(c[1] for c in cands)
    eligible = [c for c in cands if c[1] <= smin * 1.03 + 1e-18]
    best = max(eligible, key=lambda c: c[2])
    return float(best[0] * STEP)
