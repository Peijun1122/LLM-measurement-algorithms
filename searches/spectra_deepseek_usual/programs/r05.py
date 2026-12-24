import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d

STEP = 800.0


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def flat(S, w=201):
    c = gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"),
                          w / 3.0, mode="nearest")
    return S / np.maximum(c, 1e-9)


def cover(S, T):
    g = np.convolve((T < 0.995).astype(float), np.ones(5), "same") == 0
    if g.mean() > 0.35 and g.sum() > 20:
        return np.interp(np.arange(len(S)), np.flatnonzero(g), S[g])
    return S


def solve_sym(M, y):
    H = M.T @ M
    b = M.T @ y
    d = np.maximum(np.diag(H), 0.0)
    H[np.diag_indices_from(H)] += 1e-10 * (d.max() + 1e-12)
    try:
        return np.linalg.solve(H, b)
    except Exception:
        return np.linalg.lstsq(M, y, rcond=None)[0]


def peaks_of(Ls, c, k=3, sep=4.0):
    loc = [i for i in range(1, len(c) - 1)
           if c[i] >= c[i - 1] and c[i] > c[i + 1]]
    if not loc:
        loc = [int(np.argmax(c))]
    loc = sorted(set(loc), key=lambda i: -c[i])
    out = []
    for i in loc:
        den = c[i - 1] - 2.0 * c[i] + c[i + 1]
        sh = 0.5 * (c[i - 1] - c[i + 1]) / den if den < -1e-12 else 0.0
        sh = float(np.clip(sh, -0.6, 0.6))
        v = float(Ls[i]) + sh
        if all(abs(v - q) >= sep for q in out):
            out.append(v)
        if len(out) >= k:
            break
    return out


def ccf_start(p, q):
    n = len(p)
    N = 2 * n
    a = p - p.mean()
    b = q - q.mean()
    c = np.fft.irfft(np.conj(np.fft.rfft(a, N)) * np.fft.rfft(b, N), N)
    Ls = np.arange(-90, 91)
    vals = c[Ls] / np.maximum(1.0 - np.abs(Ls) / float(n), 0.05)
    i = int(np.argmax(vals))
    if 0 < i < len(Ls) - 1:
        den = vals[i - 1] - 2.0 * vals[i] + vals[i + 1]
        if den < -1e-12:
            sh = np.clip(0.5 * (vals[i - 1] - vals[i + 1]) / den, -0.6, 0.6)
            return float(Ls[i] + sh)
    return float(Ls[i])


def local_votes(hA, hB, m=128, R=90, min_count=24):
    n = len(hA)
    Ls = np.arange(-R, R + 1)
    score = np.zeros(len(Ls), float)
    pad = R
    Bp = np.r_[np.zeros(pad), hB, np.zeros(pad)]
    cb = np.r_[0.0, np.cumsum(hB)]
    cbb = np.r_[0.0, np.cumsum(hB * hB)]
    for s in range(0, n, m):
        e = min(n, s + m)
        a = hA[s:e]
        mm = len(a)
        if mm < 40:
            continue
        ca = np.r_[0.0, np.cumsum(a)]
        caa = np.r_[0.0, np.cumsum(a * a)]
        cross = np.correlate(Bp, a, mode="valid")
        pidx = pad + s + Ls
        valid_p = (pidx >= 0) & (pidx < len(cross))
        pidx = np.clip(pidx, 0, len(cross) - 1)
        xy = cross[pidx]
        j0 = s + Ls
        k0 = np.clip(np.maximum(0, -j0), 0, mm)
        k1 = np.clip(np.minimum(mm, n - j0), 0, mm)
        cnt = k1 - k0
        sa = ca[k1] - ca[k0]
        saa = caa[k1] - caa[k0]
        ja = np.clip(j0 + k0, 0, n)
        jb = np.clip(j0 + k1, 0, n)
        sb = cb[jb] - cb[ja]
        sbb = cbb[jb] - cbb[ja]
        good = valid_p & (cnt >= min_count)
        cf = np.maximum(cnt, 1).astype(float)
        num = xy - sa * sb / cf
        va = saa - sa * sa / cf
        vb = sbb - sb * sb / cf
        den = np.sqrt(np.maximum(va, 0.0) * np.maximum(vb, 0.0))
        corr = np.where(good & (den > 1e-10), num / np.maximum(den, 1e-10), 0.0)
        corr = np.clip(corr, -1.0, 1.0)
        wgt = np.sqrt(np.maximum(cnt, 0) / float(mm))
        contribution = np.maximum(corr - 0.12, 0.0) ** 2
        score += wgt * contribution
    return Ls, score


def refine(A, B, v0):
    n = len(A)
    x = np.arange(n, dtype=float)
    f = CubicSpline(x, A)
    g = f.derivative()
    X = np.polynomial.chebyshev.chebvander(2.0 * x / max(n - 1, 1) - 1.0, 3)
    m = np.ones(n, bool)
    v = float(v0)
    P = np.ones(n)
    Tval = A.copy()

    for it in range(10):
        pos = x - v
        pc = np.clip(pos, 0.0, n - 1.0)
        edge = (pos >= 2.0) & (pos <= n - 3.0)
        ok = edge & m
        Tval = f(pc)
        D = -g(pc)
        var = np.maximum(B + np.abs(Tval), 0.05)
        sw = np.sqrt(ok / var)

        M0 = (X * Tval[:, None]) * sw[:, None]
        c = solve_sym(M0, B * sw)
        P = X @ c
        M = np.column_stack((X * Tval, P * D)) * sw[:, None]
        r = (B - P * Tval) * sw
        sol = solve_sym(M, r)
        dv = float(np.clip(sol[-1], -2.0, 2.0))
        v += dv

        if it >= 3:
            rr = (B - P * Tval) / np.sqrt(var)
            sg = mad(rr[ok]) if ok.sum() > 30 else 1.0
            m = np.abs(rr) < 4.5 * max(sg, 1e-6)

        if abs(dv) < 1e-5 and it > 5:
            break

    # Final fit at converged lag, retaining only a very mild outlier rejection.
    pos = x - v
    pc = np.clip(pos, 0.0, n - 1.0)
    edge = (pos >= 2.0) & (pos <= n - 3.0)
    Tval = f(pc)
    D = -g(pc)
    var = np.maximum(B + np.abs(Tval), 0.05)
    edge_sw = np.sqrt(edge / var)
    for _ in range(2):
        sw = edge_sw * np.sqrt(np.maximum(m, 1e-4))
        M0 = (X * Tval[:, None]) * sw[:, None]
        c = solve_sym(M0, B * sw)
        P = X @ c
        rr = (B - P * Tval) / np.sqrt(var)
        sg = mad(rr[edge]) if edge.sum() > 30 else 1.0
        m = np.abs(rr) < 5.0 * max(sg, 1e-6)

    R = B - P * Tval
    valid = edge & (np.abs(R) < np.inf)  # edge mask, not outlier mask
    rr = R[valid]
    sig = mad(rr) if rr.size > 20 else 1.0
    return float(v), R, valid, float(max(sig, 1e-7))


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n == 0:
        return 0.0

    Ac = cover(A, T)
    Bc = cover(B, T)

    # High-pass absorption-like signals for patch-wise local correlation.
    pA = 1.0 - flat(Ac)
    pB = 1.0 - flat(Bc)
    hA = pA - gaussian_filter1d(pA, 12.0, mode="nearest")
    hB = pB - gaussian_filter1d(pB, 12.0, mode="nearest")

    Ls, votes = local_votes(hA, hB)
    candidates = peaks_of(Ls, votes, k=3, sep=4.0)
    g0 = ccf_start(pA, pB)
    if all(abs(g0 - q) >= 2.5 for q in candidates):
        candidates.append(g0)
    if not candidates:
        candidates = [0.0]

    # Remove near duplicates and keep at most four starts.
    uniq = []
    for v in candidates:
        if all(abs(v - q) >= 1.5 for q in uniq):
            uniq.append(float(v))
    candidates = uniq[:4]

    fits = [refine(Ac, Bc, v0) for v0 in candidates]

    # Common robust scale, then a Huber score with a linear tail.  The linear
    # tail keeps sparse stellar lines influential instead of discarding them.
    common = max(min(f[3] for f in fits), 1e-6)
    best_v = fits[0][0]
    best_score = np.inf
    for v, R, valid, sg in fits:
        if valid.sum() < 50:
            continue
        z = np.abs(R[valid]) / common
        z = np.minimum(z, 18.0)
        kap = 2.5
        rho = np.where(z <= kap, 0.5 * z * z, kap * (z - 0.5 * kap))
        score = float(rho.mean())
        # Mild preference for not throwing away large fractions of the window.
        score += 0.01 * (1.0 - float(valid.mean()))
        if score < best_score:
            best_score = score
            best_v = v

    return float(best_v * STEP)
