import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d

STEP = 800.0
CLIP = 4.0
LEDGE = 2.0


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def flat(S, w=201):
    c = gaussian_filter1d(
        percentile_filter(S, 95, w, mode="nearest"),
        w / 3.0, mode="nearest"
    )
    return S / np.maximum(c, 1e-9)


def cover(S, T):
    bad = T < 0.995
    good_pix = np.convolve(bad.astype(float), np.ones(5), "same") == 0.0
    if good_pix.mean() > 0.35 and good_pix.sum() > 20:
        idx = np.flatnonzero(good_pix)
        return np.interp(np.arange(len(S)), idx, S[idx])
    return S


def corr_curve(a, b):
    n = len(a)
    N = 2 * n
    aa = a - a.mean()
    bb = b - b.mean()
    cc = np.fft.irfft(
        np.conj(np.fft.rfft(aa, N)) * np.fft.rfft(bb, N), N
    )
    L = np.arange(-90, 91)
    q = cc[L] / (1.0 - np.abs(L) / float(n))
    q = np.nan_to_num(q, nan=-2.0, posinf=-2.0, neginf=-2.0)
    return L, q


def top_peaks(L, q, k=3, sep=3.0):
    if len(q) < 3:
        return []
    loc = [i for i in range(1, len(q) - 1)
           if q[i] >= q[i - 1] and q[i] > q[i + 1]]
    if not loc:
        loc = [int(np.argmax(q))]
    loc = sorted(set(loc), key=lambda i: -q[i])
    out = []
    for i in loc:
        den = q[i - 1] - 2.0 * q[i] + q[i + 1]
        sh = 0.5 * (q[i - 1] - q[i + 1]) / den if den < -1e-14 else 0.0
        sh = float(np.clip(sh, -0.6, 0.6))
        v = float(L[i]) + sh
        if all(abs(v - u) >= sep for u in out):
            out.append(v)
        if len(out) >= k:
            break
    return out


def solve(A, B, v0, it_max=12):
    n = len(A)
    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, A)
        g = f.derivative()
    except Exception:
        return 0.0, None

    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, 3)
    m = np.ones(n, bool)
    v = float(np.clip(v0, -89.0, 89.0))
    P = np.ones(n)
    Tval = np.ones(n)
    valid = np.ones(n, bool)
    c = np.ones(X.shape[1])

    for k in range(it_max):
        pos = x - v
        valid = (pos >= LEDGE) & (pos <= n - 1.0 - LEDGE)
        ok = valid & m
        if ok.sum() < 80:
            m = np.ones(n, bool)
            ok = valid
        if ok.sum() < 40:
            break

        pc = np.clip(pos, 0.0, n - 1.0)
        Tval = f(pc)
        D = -g(pc)
        base_w = 1.0 / np.maximum(B + np.abs(Tval), 0.05)
        sw = np.sqrt(np.maximum(base_w * ok, 0.0))

        M = (X * Tval[:, None]) * sw[:, None]
        try:
            c = np.linalg.lstsq(M, B * sw, rcond=None)[0]
        except Exception:
            break
        P = X @ c

        J = np.c_[X * Tval[:, None], P * D] * sw[:, None]
        r = (B - P * Tval) * sw
        try:
            sol = np.linalg.lstsq(J, r, rcond=None)[0]
            dv = float(np.clip(sol[-1], -2.0, 2.0))
        except Exception:
            dv = 0.0
        if not np.isfinite(dv):
            dv = 0.0
        v = float(np.clip(v + dv, -89.0, 89.0))

        if k >= 3:
            rr = (B - P * Tval) / np.sqrt(
                np.maximum(B + np.abs(Tval), 0.05)
            )
            sel = valid & m
            if sel.sum() < 30:
                sel = valid
            sg = mad(rr[sel]) if sel.sum() else 1.0
            newm = np.abs(rr) < CLIP * max(sg, 1e-7)
            if (valid & newm).sum() >= 70:
                m = newm

        if abs(dv) < 1e-5 and k > 5:
            break

    pos = x - v
    valid = (pos >= LEDGE) & (pos <= n - 1.0 - LEDGE)
    pc = np.clip(pos, 0.0, n - 1.0)
    Tval = f(pc)
    ok = valid & m
    if ok.sum() < 60:
        ok = valid
    base_w = 1.0 / np.maximum(B + np.abs(Tval), 0.05)
    sw = np.sqrt(np.maximum(base_w * ok, 0.0))
    try:
        c = np.linalg.lstsq((X * Tval[:, None]) * sw[:, None],
                            B * sw, rcond=None)[0]
        P = X @ c
    except Exception:
        P = np.ones(n)

    resid = B - P * Tval
    rr = resid / np.sqrt(np.maximum(B + np.abs(Tval), 0.05))
    return float(np.clip(v, -90.0, 90.0)), rr, valid, m


def huber_score(results):
    scales = []
    for v, rr, valid, m in results:
        if rr is None or valid is None or valid.sum() < 40:
            scales.append(1e9)
            continue
        scales.append(max(mad(rr[valid]), 1e-7))
    common = max(min(scales), 1e-7)
    delta = 4.0
    out = []
    for v, rr, valid, m in results:
        if rr is None or valid is None or valid.sum() < 40:
            out.append(1e12)
            continue
        z = np.abs(rr[valid]) / common
        z = np.minimum(z, 40.0)
        rho = np.where(z <= delta, 0.5 * z * z,
                       delta * (z - 0.5 * delta))
        sc = float(np.mean(rho))
        frac = float(np.mean(m[valid])) if valid.any() else 0.0
        sc += 0.05 * (1.0 - frac)
        out.append(sc)
    return out


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n < 64:
        return 0.0

    A = np.nan_to_num(A, nan=0.01, posinf=1.0, neginf=0.008)
    B = np.nan_to_num(B, nan=0.01, posinf=1.0, neginf=0.008)
    T = np.clip(np.nan_to_num(T, nan=1.0), 0.0, 1.0)
    A = np.maximum(A, 0.008)
    B = np.maximum(B, 0.008)

    Ac = cover(A, T)
    Bc = cover(B, T)

    fa = 1.0 - flat(Ac)
    fb = 1.0 - flat(Bc)
    L, q = corr_curve(fa, fb)
    if not np.isfinite(q).all() or q.size == 0:
        return 0.0

    imax = int(np.argmax(q))
    v0 = float(L[imax])
    vf, rrf, validf, mf = solve(Ac, Bc, v0)
    if rrf is None:
        return float(vf * STEP)

    # Decide whether the single CCF start needs alternatives.
    valid_base = validf
    if valid_base.sum() < 40:
        return float(np.clip(vf, -90, 90) * STEP)
    rrsel = rrf[valid_base]
    sg = max(mad(rrsel), 1e-7)
    clipped_frac = float(np.mean(np.abs(rrsel) > CLIP * sg))
    qmax = float(q[imax])
    peaks = top_peaks(L, q, k=3, sep=3.0)
    ambiguous = (len(peaks) > 1 and
                 float(q[int(np.clip(round(peaks[1]) + 90, 0, len(q) - 1))])
                 > 0.88 * qmax)
    weak = qmax < 0.20

    if clipped_frac < 0.18 and not ambiguous and not weak:
        return float(np.clip(vf, -90, 90) * STEP)

    # Additional candidate lags: CCF peaks, absorption-only CCF, and derivative CCF.
    cand = [v0]
    for p in peaks:
        if all(abs(p - u) >= 2.5 for u in cand):
            cand.append(float(p))

    pa = np.clip(fa, 0.0, None)
    pb = np.clip(fb, 0.0, None)
    _, qa = corr_curve(pa, pb)
    for p in top_peaks(L, qa, k=2, sep=3.0):
        if all(abs(p - u) >= 2.5 for u in cand):
            cand.append(float(p))

    da = np.gradient(pa)
    db = np.gradient(pb)
    sda = max(mad(da), 1e-6)
    sdb = max(mad(db), 1e-6)
    da = np.clip(da, -4.0 * sda, 4.0 * sda)
    db = np.clip(db, -4.0 * sdb, 4.0 * sdb)
    _, qd = corr_curve(da, db)
    for p in top_peaks(L, qd, k=1, sep=3.0):
        if all(abs(p - u) >= 2.5 for u in cand):
            cand.append(float(p))

    cand = cand[:5]
    results = [(vf, rrf, validf, mf)]
    for vv in cand[1:]:
        vr, rr, valid, mask = solve(Ac, Bc, vv)
        if rr is not None:
            results.append((vr, rr, valid, mask))

    if len(results) == 1:
        return float(np.clip(vf, -90, 90) * STEP)

    scores = huber_score(results)
    # Keep the original start unless another candidate is clearly better.
    best_i = 0
    best_s = scores[0] - 0.02
    for i in range(1, len(scores)):
        if scores[i] < best_s:
            best_s = scores[i]
            best_i = i

    vbest = results[best_i][0]
    if not np.isfinite(vbest):
        vbest = vf
    return float(np.clip(vbest, -90.0, 90.0) * STEP)
