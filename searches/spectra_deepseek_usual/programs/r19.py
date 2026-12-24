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
    w = int(w) | 1
    c = percentile_filter(S, 95, w, mode="nearest")
    c = gaussian_filter1d(c, w / 3.0, mode="nearest")
    return S / np.maximum(c, 1e-9)


def cover(S, T):
    bad = T < 0.995
    good = np.convolve(bad.astype(float), np.ones(5, dtype=float), "same") == 0.0
    if good.mean() > 0.35 and good.sum() > 20:
        idx = np.flatnonzero(good)
        return np.interp(np.arange(len(S)), idx.astype(float), S[idx])
    return S.copy()


def ccf_peaks(a, b, weights=None, k=3, sep=3.0):
    n = len(a)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if weights is None:
        aa = a - a.mean()
        bb = b - b.mean()
    else:
        w = np.maximum(np.asarray(weights, float), 0.0)
        sw = float(w.sum())
        if sw < 1e-9:
            return []
        aa = (a - float((w * a).sum()) / sw) * w
        bb = (b - float((w * b).sum()) / sw) * w
    N = 2 * n
    cc = np.fft.irfft(np.conj(np.fft.rfft(aa, N)) * np.fft.rfft(bb, N), N)
    ca = np.r_[0.0, np.cumsum(aa * aa)]
    cb = np.r_[0.0, np.cumsum(bb * bb)]
    Ls = np.arange(-90, 91)
    q = np.full(len(Ls), -2.0, float)
    for j, L in enumerate(Ls):
        L = int(L)
        if L >= 0:
            ea = ca[n - L]
            eb = cb[n] - cb[L]
            cv = cc[L]
        else:
            ea = ca[n] - ca[-L]
            eb = cb[n + L]
            cv = cc[N + L]
        den = np.sqrt(max(ea, 0.0) * max(eb, 0.0))
        if den > 1e-12:
            q[j] = cv / den
    if not np.isfinite(q).all():
        return []
    loc = [i for i in range(1, len(q) - 1) if q[i] >= q[i - 1] and q[i] > q[i + 1]]
    if not loc:
        loc = [int(np.argmax(q))]
    loc = sorted(set(loc), key=lambda i: -q[i])
    out = []
    for i in loc:
        den = q[i - 1] - 2.0 * q[i] + q[i + 1]
        sh = 0.5 * (q[i - 1] - q[i + 1]) / den if den < -1e-14 else 0.0
        sh = float(np.clip(sh, -0.6, 0.6))
        v = float(Ls[i]) + sh
        if all(abs(v - u) >= sep for u in out):
            out.append(v)
        if len(out) >= k:
            break
    return out


def common_stationary_mask(Ac, Bc, T):
    n = len(Ac)
    a = gaussian_filter1d(1.0 - flat(Ac), 0.8, mode="nearest")
    b = gaussian_filter1d(1.0 - flat(Bc), 0.8, mode="nearest")
    clean_t = T > 0.995
    if clean_t.sum() < 100:
        clean_t = np.ones(n, bool)
    ta = max(3.2 * mad(a[clean_t]), 0.025)
    tb = max(3.2 * mad(b[clean_t]), 0.025)
    hit = (a > ta) & (b > tb) & clean_t
    # Require an exactly coincident strong feature, then mask its line wings.
    hit = np.convolve(hit.astype(float), np.ones(5, dtype=float), "same") > 0.0
    good = ~hit
    rem = 1.0 - good.mean()
    if good.mean() < 0.55 or rem < 0.003:
        return None
    return good


def solve(A, B, v0, base_mask=None, it_max=12):
    n = len(A)
    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, A)
        g = f.derivative()
    except Exception:
        return float(np.clip(v0, -89.0, 89.0)), None, None

    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, 3)
    m = np.ones(n, bool)
    oc = np.ones(n, bool) if base_mask is None else np.asarray(base_mask, bool)
    v = float(np.clip(v0, -89.0, 89.0))
    valid = np.ones(n, bool)

    for k in range(it_max):
        pos = x - v
        valid = (pos >= LEDGE) & (pos <= n - 1.0 - LEDGE)
        ok = valid & m & oc
        if ok.sum() < 70:
            ok = valid & oc
        if ok.sum() < 45:
            ok = valid & m
        if ok.sum() < 40:
            break

        pc = np.clip(pos, 0.0, n - 1.0)
        Tv = f(pc)
        D = -g(pc)
        base_w = 1.0 / np.maximum(B + np.abs(Tv), 0.05)
        sw = np.sqrt(np.maximum(base_w * ok, 0.0))

        try:
            c = np.linalg.lstsq((X * Tv[:, None]) * sw[:, None],
                                B * sw, rcond=None)[0]
            P = X @ c
        except Exception:
            break

        J = np.c_[X * Tv[:, None], P * D] * sw[:, None]
        r = (B - P * Tv) * sw
        try:
            dv = float(np.clip(np.linalg.lstsq(J, r, rcond=None)[0][-1], -2.0, 2.0))
        except Exception:
            dv = 0.0
        if not np.isfinite(dv):
            dv = 0.0
        v = float(np.clip(v + dv, -89.0, 89.0))

        if k >= 3:
            rr = (B - P * Tv) / np.sqrt(np.maximum(B + np.abs(Tv), 0.05))
            sel = valid & m & oc
            if sel.sum() < 30:
                sel = valid & oc
            if sel.sum() < 20:
                sel = valid
            sg = mad(rr[sel]) if sel.sum() else 1.0
            newm = np.abs(rr) < CLIP * max(sg, 1e-7)
            if (valid & newm & oc).sum() >= 65:
                m = newm

        if abs(dv) < 1e-5 and k > 5:
            break

    pos = x - v
    valid = (pos >= LEDGE) & (pos <= n - 1.0 - LEDGE)
    pc = np.clip(pos, 0.0, n - 1.0)
    Tv = f(pc)
    ok = valid & m & oc
    if ok.sum() < 60:
        ok = valid & oc
    if ok.sum() < 40:
        ok = valid
    base_w = 1.0 / np.maximum(B + np.abs(Tv), 0.05)
    sw = np.sqrt(np.maximum(base_w * ok, 0.0))
    try:
        c = np.linalg.lstsq((X * Tv[:, None]) * sw[:, None],
                            B * sw, rcond=None)[0]
        P = X @ c
    except Exception:
        P = np.ones(n)
    rr = (B - P * Tv) / np.sqrt(np.maximum(B + np.abs(Tv), 0.05))
    return float(np.clip(v, -90.0, 90.0)), rr, valid


def score_results(results, clean_mask, T):
    sels, scales = [], []
    for v, rr, valid in results:
        if rr is None or valid is None:
            sels.append(None)
            scales.append(1e9)
            continue
        sel = valid & clean_mask & (T > 0.20)
        if sel.sum() < 50:
            sel = valid & clean_mask
        if sel.sum() < 30:
            sel = valid
        sels.append(sel)
        scales.append(max(mad(rr[sel]) if sel.sum() else 1e9, 1e-7))
    common = max(min(scales), 1e-7)
    delta = 4.0
    out = []
    for (v, rr, valid), sel in zip(results, sels):
        if rr is None or sel is None or sel.sum() < 20:
            out.append(1e12)
            continue
        z = np.abs(rr[sel]) / common
        z = np.minimum(z, 40.0)
        rho = np.where(z <= delta, 0.5 * z * z,
                       delta * (z - 0.5 * delta))
        out.append(float(np.mean(rho)))
    return out


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n < 64:
        return 0.0

    A = np.maximum(np.nan_to_num(A, nan=0.01, posinf=1.0, neginf=0.008), 0.008)
    B = np.maximum(np.nan_to_num(B, nan=0.01, posinf=1.0, neginf=0.008), 0.008)
    T = np.clip(np.nan_to_num(T, nan=1.0), 0.0, 1.0)

    Ac = cover(A, T)
    Bc = cover(B, T)

    sa = 1.0 - flat(Ac)
    sb = 1.0 - flat(Bc)
    peaks0 = ccf_peaks(sa, sb, None, k=1, sep=3.0)
    v0 = float(peaks0[0]) if peaks0 else 0.0
    v_raw, rr_raw, valid_raw = solve(Ac, Bc, v0, None)
    if rr_raw is None:
        return float(np.clip(v_raw, -90.0, 90.0) * STEP)

    good = common_stationary_mask(Ac, Bc, T)
    if good is None:
        return float(np.clip(v_raw, -90.0, 90.0) * STEP)

    mpeaks = ccf_peaks(sa, sb, good.astype(float), k=3, sep=3.0)
    if not mpeaks:
        return float(np.clip(v_raw, -90.0, 90.0) * STEP)

    results = [(v_raw, rr_raw, valid_raw)]
    seen = [v_raw]
    for vp in mpeaks:
        vp = float(np.clip(vp, -89.0, 89.0))
        if any(abs(vp - u) < 0.35 for u in seen):
            continue
        vm, rrm, validm = solve(Ac, Bc, vp, good)
        if rrm is None:
            continue
        seen.append(vp)
        results.append((vm, rrm, validm))
        if len(results) >= 4:
            break

    if len(results) == 1:
        return float(np.clip(v_raw, -90.0, 90.0) * STEP)

    scores = score_results(results, good, T)
    base_score = scores[0]
    best_i = 0
    best_score = base_score
    for i in range(1, len(results)):
        vi = results[i][0]
        if abs(vi - v_raw) < 0.05:
            continue
        if scores[i] < best_score:
            best_score = scores[i]
            best_i = i

    v = v_raw
    # Require a clear, substantial improvement on the non-stationary pixels.
    if best_i != 0 and best_score < base_score * 0.94:
        v = results[best_i][0]
    if not np.isfinite(v):
        v = v_raw
    return float(np.clip(v, -90.0, 90.0) * STEP)
