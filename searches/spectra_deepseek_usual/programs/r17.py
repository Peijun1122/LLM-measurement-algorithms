import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d

STEP = 800.0
CLIP = 4.0


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def flat(S, w=201):
    w = int(w) | 1
    c = gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"),
                          w / 3.0, mode="nearest")
    return S / np.maximum(c, 1e-9)


def cover(S, T):
    bad = T < 0.995
    good = np.convolve(bad.astype(float), np.ones(5), "same") == 0.0
    if good.mean() > 0.35 and good.sum() > 20:
        idx = np.flatnonzero(good)
        return np.interp(np.arange(len(S)), idx, S[idx])
    return S


def ccf_start(A, B):
    n = len(A)
    a = 1.0 - flat(A)
    b = 1.0 - flat(B)
    a = a - a.mean()
    b = b - b.mean()
    N = 2 * n
    c = np.fft.irfft(np.conj(np.fft.rfft(a, N)) *
                     np.fft.rfft(b, N), N)
    L = np.arange(-90, 91)
    q = c[L] / (1.0 - np.abs(L) / float(n))
    q = np.nan_to_num(q, nan=-2.0, posinf=-2.0, neginf=-2.0)
    return float(L[int(np.argmax(q))])


def solve(A, B, v0, it=12):
    n = len(A)
    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, A)
        g = f.derivative()
    except Exception:
        return float(np.clip(v0, -90.0, 90.0))

    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, 3)
    m = np.ones(n, bool)
    v = float(np.clip(v0, -89.0, 89.0))

    for k in range(it):
        pos = x - v
        valid = (pos >= 2.0) & (pos <= n - 3.0)
        ok = valid & m
        if ok.sum() < 80:
            m = np.ones(n, bool)
            ok = valid
        if ok.sum() < 40:
            break

        pc = np.clip(pos, 0.0, n - 1.0)
        Tm = f(pc)
        D = -g(pc)
        base_w = 1.0 / np.maximum(B + np.abs(Tm), 0.05)
        sw = np.sqrt(np.maximum(base_w * ok, 0.0))

        M = (X * Tm[:, None]) * sw[:, None]
        try:
            c = np.linalg.lstsq(M, B * sw, rcond=None)[0]
        except Exception:
            break
        P = X @ c

        J = np.c_[X * Tm[:, None], P * D] * sw[:, None]
        r = (B - P * Tm) * sw
        try:
            sol = np.linalg.lstsq(J, r, rcond=None)[0]
            dv = float(np.clip(sol[-1], -2.0, 2.0))
        except Exception:
            dv = 0.0
        if not np.isfinite(dv):
            dv = 0.0
        v = float(np.clip(v + dv, -89.0, 89.0))

        if k >= 3:
            rr = (B - P * Tm) / np.sqrt(np.maximum(B + np.abs(Tm), 0.05))
            sel = valid & m
            if sel.sum() < 30:
                sel = valid
            sg = mad(rr[sel]) if sel.sum() else 1.0
            newm = np.abs(rr) < CLIP * max(sg, 1e-7)
            if (valid & newm).sum() >= 70:
                m = newm

        if abs(dv) < 1e-5 and k > 5:
            break

    return float(np.clip(v, -90.0, 90.0))


def detect_steps(S):
    """Find persistent continuum jumps, not ordinary absorption lines."""
    n = len(S)
    if n < 140:
        return []
    f = flat(S)
    sm = gaussian_filter1d(f, 2.0, mode="nearest")
    cand = []
    for i in range(38, n - 38, 2):
        near = (np.median(sm[i + 2:i + 8]) -
                np.median(sm[i - 8:i - 2]))
        far = (np.median(sm[i + 18:i + 44]) -
               np.median(sm[i - 44:i - 18]))
        if abs(near) < 0.055:
            continue
        if near * far <= 0.0:
            continue
        if abs(far) < 0.32 * abs(near):
            continue
        cand.append((min(abs(near), abs(far)), i))
    cand.sort(reverse=True)
    out = []
    for _, i in cand:
        if all(abs(i - j) >= 45 for j in out):
            out.append(i)
        if len(out) >= 2:
            break
    return sorted(out)


def segment_flat(S, cuts):
    n = len(S)
    b = [0] + list(cuts) + [n]
    out = np.empty_like(S)
    for a, e in zip(b[:-1], b[1:]):
        seg = S[a:e]
        L = len(seg)
        if L < 15:
            out[a:e] = seg / max(np.median(seg), 1e-9)
            continue
        w = min(101, L if L % 2 == 1 else L - 1)
        w = max(5, w)
        c = percentile_filter(seg, 95, w, mode="nearest")
        c = gaussian_filter1d(c, max(1.0, w / 5.0), mode="nearest")
        out[a:e] = seg / np.maximum(c, 1e-9)
    return out


def residuals(A, B, v, T):
    n = len(A)
    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, A)
    except Exception:
        return np.ones(n), np.zeros(n, bool)
    pos = x - v
    valid = (pos >= 2.0) & (pos <= n - 3.0)
    pc = np.clip(pos, 0.0, n - 1.0)
    Tm = f(pc)
    base_w = 1.0 / np.maximum(B + np.abs(Tm), 0.05)
    ok = valid & (T > 0.15)
    if ok.sum() < 60:
        ok = valid
    sw = np.sqrt(np.maximum(base_w * ok, 0.0))
    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, 3)
    try:
        c = np.linalg.lstsq((X * Tm[:, None]) * sw[:, None],
                            B * sw, rcond=None)[0]
        P = X @ c
    except Exception:
        P = np.ones(n)
    rr = (B - P * Tm) / np.sqrt(np.maximum(B + np.abs(Tm), 0.05))
    return rr, ok


def choose_best(A, B, T, velocities):
    rrlist, sells, scales = [], [], []
    for v in velocities:
        rr, sel = residuals(A, B, v, T)
        rrlist.append(rr)
        sells.append(sel)
        scales.append(max(mad(rr[sel]) if sel.sum() > 20 else 1.0, 1e-7))
    common = max(min(scales), 1e-7)
    delta = 4.0
    scores = []
    for rr, sel in zip(rrlist, sells):
        if sel.sum() < 30:
            scores.append(1e9)
            continue
        z = np.abs(rr[sel]) / common
        z = np.minimum(z, 40.0)
        rho = np.where(z <= delta, 0.5 * z * z,
                       delta * (z - 0.5 * delta))
        scores.append(float(np.mean(rho)))
    order = np.argsort(scores)
    return velocities[int(order[0])], scores[int(order[0])], scores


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

    v0 = ccf_start(Ac, Bc)
    v_raw = solve(Ac, Bc, v0)

    candidates = [v_raw]

    # A locally flattened start helps dense bands and join artefacts.
    try:
        vf = solve(flat(Ac), flat(Bc), v0, it=10)
        vf = solve(Ac, Bc, vf, it=10)
        candidates.append(vf)
    except Exception:
        pass

    cuts = sorted(set(detect_steps(Ac) + detect_steps(Bc)))
    if cuts:
        try:
            As = segment_flat(Ac, cuts)
            Bs = segment_flat(Bc, cuts)
            vs0 = ccf_start(As, Bs)
            vs = solve(As, Bs, vs0, it=10)
            vs = solve(Ac, Bc, vs, it=10)
            candidates.append(vs)
        except Exception:
            pass

    # If starts disagree only by subpixel amounts, keep the proven raw solution.
    if len(candidates) == 1 or (max(candidates) - min(candidates) < 0.03):
        v = v_raw
    else:
        # Deduplicate nearly identical candidates.
        uniq = []
        for v in candidates:
            if np.isfinite(v) and all(abs(v - u) > 0.02 for u in uniq):
                uniq.append(float(v))
        if len(uniq) <= 1:
            v = v_raw
        else:
            best, bs, scores = choose_best(Ac, Bc, T, uniq)
            i_raw = min(range(len(uniq)), key=lambda i: abs(uniq[i] - v_raw))
            # Keep h4 behaviour unless an alternative is clearly better.
            if scores[i_raw] < float(np.min(scores)) * 1.025:
                v = v_raw
            else:
                v = best

    if not np.isfinite(v):
        v = v_raw
    return float(np.clip(v, -90.0, 90.0) * STEP)

