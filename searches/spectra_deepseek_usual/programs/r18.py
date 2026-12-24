import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d, median_filter

STEP = 800.0
CLIP = 4.0
DEG = 3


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


def estimate_jump(Sc, c):
    n = len(Sc)
    if c < 36 or c > n - 36:
        return 0.0
    nl = np.median(Sc[c - 9:c - 2])
    nr = np.median(Sc[c + 2:c + 9])
    fl = np.median(Sc[c - 44:c - 18])
    fr = np.median(Sc[c + 18:c + 44])
    near = nr - nl
    far = fr - fl
    # near spans 10 px, far spans 62 px.  Solve jump + slope*distance.
    j = (near * 62.0 - far * 10.0) / 52.0
    if not np.isfinite(j):
        return 0.0
    return float(j)


def fix_joins(S, T):
    n = len(S)
    if n < 160:
        return S.copy(), []
    Sc = cover(S, T)
    mn = median_filter(Sc, size=7, mode="nearest")
    mf = median_filter(Sc, size=25, mode="nearest")
    m3 = median_filter(Sc, size=3, mode="nearest")

    hp = Sc - gaussian_filter1d(Sc, 1.5, mode="nearest")
    good = T > 0.30
    noise = mad(hp[good]) if good.sum() > 80 else mad(hp)
    thr = max(0.020, 2.2 * noise)

    idx = np.arange(36, n - 36)
    near = mn[idx + 5] - mn[idx - 5]
    far = mf[idx + 31] - mf[idx - 31]
    imm = m3[idx + 2] - m3[idx - 2]
    j = (near * 62.0 - far * 10.0) / 52.0

    cond = (
        (np.abs(j) > thr)
        & (near * far > 0.0)
        & (np.abs(far) > 0.28 * np.abs(near))
        & (imm * j > 0.0)
        & (np.abs(imm) > 0.30 * np.abs(j))
        & np.isfinite(j)
    )
    if not np.any(cond):
        return S.copy(), []

    cand = idx[cond]
    score = np.abs(j[cond])
    order = np.argsort(-score)
    cuts = []
    for k in order:
        c = int(cand[k])
        if all(abs(c - u) >= 55 for u in cuts):
            cuts.append(c)
        if len(cuts) >= 2:
            break
    if not cuts:
        return S.copy(), []

    cuts.sort()
    jumps = [(c, estimate_jump(Sc, c)) for c in cuts]
    corr = np.zeros(n, float)
    for c, jj in jumps:
        if abs(jj) > thr * 0.7:
            corr[c:] += jj
    out = S - corr
    kept = [c for c, jj in jumps if abs(jj) > thr * 0.7]
    return out, kept


def corr_curve(a, b):
    n = len(a)
    aa = np.asarray(a, float)
    bb = np.asarray(b, float)
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    N = 2 * n
    cc = np.fft.irfft(np.conj(np.fft.rfft(aa, N)) * np.fft.rfft(bb, N), N)
    L = np.arange(-90, 91)
    q = cc[L] / (1.0 - np.abs(L) / float(n))
    q = np.nan_to_num(q, nan=-2.0, posinf=-2.0, neginf=-2.0)
    return L, q


def peak_value(q, lag):
    i = int(np.clip(round(lag) + 90, 1, len(q) - 2))
    den = q[i - 1] - 2.0 * q[i] + q[i + 1]
    sh = 0.5 * (q[i - 1] - q[i + 1]) / den if den < -1e-14 else 0.0
    sh = float(np.clip(sh, -0.6, 0.6))
    return float(np.arange(-90, 91)[i]) + sh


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


def line_positions(sig, good, maxn=24):
    sm = gaussian_filter1d(sig, 1.0, mode="nearest")
    gv = sm[good]
    if gv.size < 12:
        return np.array([]), np.array([])
    sc = mad(gv)
    thr = 2.6 * sc
    loc = np.flatnonzero(
        (sm[1:-1] > sm[:-2])
        & (sm[1:-1] >= sm[2:])
        & good[1:-1]
        & (sm[1:-1] > thr)
    ) + 1
    if len(loc) == 0:
        return np.array([]), np.array([])
    loc = loc[np.argsort(-sm[loc])]
    pos, dep = [], []
    for i in loc:
        if any(abs(i - p) < 2.5 for p in pos):
            continue
        den = sm[i - 1] - 2.0 * sm[i] + sm[i + 1]
        sh = 0.5 * (sm[i - 1] - sm[i + 1]) / den if den < -1e-12 else 0.0
        sh = float(np.clip(sh, -0.7, 0.7))
        pos.append(float(i) + sh)
        dep.append(float(max(sm[i], 1e-6)))
        if len(pos) >= maxn:
            break
    return np.asarray(pos), np.asarray(dep)


def vote_candidates(pa, da, pb, db):
    if len(pa) == 0 or len(pb) == 0:
        return []
    votes = np.zeros(181, float)
    for i in range(len(pa)):
        for j in range(len(pb)):
            dd = pb[j] - pa[i]
            if -90.5 <= dd <= 90.5:
                k = int(round(dd)) + 90
                if 0 <= k < 181:
                    votes[k] += min(da[i], db[j])
    if votes.sum() <= 0:
        return []
    votes = np.convolve(votes, np.array([0.25, 0.5, 0.25]), mode="same")
    L = np.arange(-90, 91)
    return top_peaks(L, votes, k=2, sep=4.0)


def solve(A, B, T, v0, deg=DEG):
    n = len(A)
    x = np.arange(n, dtype=float)
    try:
        f = CubicSpline(x, A)
        g = f.derivative()
    except Exception:
        return float(np.clip(v0, -90, 90)), None, None, None

    X = np.polynomial.chebyshev.chebvander(2.0 * x / n - 1.0, deg)
    m = np.ones(n, bool)
    v = float(np.clip(v0, -89.0, 89.0))
    rr = np.zeros(n)
    rel = np.ones(n)
    valid = np.ones(n, bool)

    for k in range(13):
        pos = x - v
        valid = (pos >= 2.0) & (pos <= n - 3.0)
        pc = np.clip(pos, 0.0, n - 1.0)
        Tv = f(pc)
        D = -g(pc)

        tsrc = np.interp(pc, x, T)
        rel = np.sqrt(np.clip(np.minimum(T, tsrc), 0.04, 1.0))

        ok = valid & m
        okw = ok & (rel > 0.15)
        if okw.sum() < 80:
            okw = ok
        if okw.sum() < 40:
            break

        var = np.maximum(B + np.abs(Tv), 0.05)
        sw = np.sqrt(np.maximum(okw * rel / var, 0.0))

        M = (X * Tv[:, None]) * sw[:, None]
        try:
            c = np.linalg.lstsq(M, B * sw, rcond=None)[0]
        except Exception:
            break
        P = X @ c

        J = np.c_[X * Tv[:, None], P * D] * sw[:, None]
        r = (B - P * Tv) * sw
        try:
            sol = np.linalg.lstsq(J, r, rcond=None)[0]
            dv = float(np.clip(sol[-1], -2.0, 2.0))
        except Exception:
            dv = 0.0
        if not np.isfinite(dv):
            dv = 0.0
        v = float(np.clip(v + dv, -89.0, 89.0))

        if k >= 2:
            rr = (B - P * Tv) / np.sqrt(var)
            sel = valid & m & (rel > 0.35)
            if sel.sum() < 50:
                sel = valid & (rel > 0.20)
            if sel.sum() < 30:
                sel = valid
            sg = mad(rr[sel]) if sel.sum() else 1.0
            newm = np.abs(rr) < CLIP * max(sg, 1e-7)
            if (valid & newm & (rel > 0.15)).sum() >= 80:
                m = newm

        if abs(dv) < 1e-5 and k > 5:
            break

    # Final fit at converged velocity.
    pos = x - v
    valid = (pos >= 2.0) & (pos <= n - 3.0)
    pc = np.clip(pos, 0.0, n - 1.0)
    Tv = f(pc)
    tsrc = np.interp(pc, x, T)
    rel = np.sqrt(np.clip(np.minimum(T, tsrc), 0.04, 1.0))
    ok = valid & m & (rel > 0.15)
    if ok.sum() < 60:
        ok = valid & m
    if ok.sum() < 40:
        ok = valid
    var = np.maximum(B + np.abs(Tv), 0.05)
    sw = np.sqrt(np.maximum(ok * rel / var, 0.0))
    try:
        c = np.linalg.lstsq((X * Tv[:, None]) * sw[:, None],
                            B * sw, rcond=None)[0]
        P = X @ c
    except Exception:
        P = np.ones(n)
    rr = (B - P * Tv) / np.sqrt(var)
    return float(np.clip(v, -90.0, 90.0)), rr, valid, rel


def score_results(results):
    scales = []
    for r in results:
        v, rr, valid, rel = r
        if rr is None or valid is None:
            scales.append(1e9)
            continue
        sel = valid & (rel > 0.35)
        if sel.sum() < 50:
            sel = valid & (rel > 0.20)
        if sel.sum() < 30:
            sel = valid
        scales.append(max(mad(rr[sel]) if sel.sum() else 1e9, 1e-7))
    common = max(min(scales), 1e-7)
    delta = 3.5
    out = []
    for r in results:
        v, rr, valid, rel = r
        if rr is None or valid is None:
            out.append(1e12)
            continue
        sel = valid & (rel > 0.35)
        if sel.sum() < 50:
            sel = valid & (rel > 0.20)
        if sel.sum() < 30:
            sel = valid
        if sel.sum() < 20:
            out.append(1e12)
            continue
        z = np.abs(rr[sel]) / common
        z = np.minimum(z, 40.0)
        rho = np.where(z <= delta, 0.5 * z * z,
                       delta * (z - 0.5 * delta))
        w = np.maximum(rel[sel], 0.05)
        out.append(float((w * rho).sum() / np.maximum(w.sum(), 1e-9)))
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

    Af, cutsA = fix_joins(A, T)
    Bf, cutsB = fix_joins(B, T)

    Ac = cover(Af, T)
    Bc = cover(Bf, T)

    fa = flat(Ac)
    fb = flat(Bc)
    sa = 1.0 - fa
    sb = 1.0 - fb

    # Standard CCF candidates.
    L, q0 = corr_curve(sa, sb)
    if not np.isfinite(q0).all() or q0.size == 0:
        return 0.0
    cands = top_peaks(L, q0, k=3, sep=3.0)
    if not cands:
        cands = [float(L[int(np.argmax(q0))])]
    base_start = cands[0]

    # Clipped CCF limits strong join/telluric outliers.
    scale = mad(sa[(T > 0.15)]) if (T > 0.15).sum() > 80 else mad(sa)
    scale = max(scale, 1e-6)
    ca = np.clip(sa, -2.5 * scale, 5.0 * scale)
    cb = np.clip(sb, -2.5 * scale, 5.0 * scale)
    _, q1 = corr_curve(ca, cb)
    for p in top_peaks(L, q1, k=2, sep=3.0):
        if all(abs(p - u) >= 2.5 for u in cands):
            cands.append(p)

    # Positive (absorption-only) CCF.
    pa_sig = np.clip(sa, 0.0, None)
    pb_sig = np.clip(sb, 0.0, None)
    _, q2 = corr_curve(pa_sig, pb_sig)
    for p in top_peaks(L, q2, k=1, sep=3.0):
        if all(abs(p - u) >= 2.5 for u in cands):
            cands.append(p)

    # Paired line-centre vote candidates help sparse spectra.
    good = T > 0.20
    if len(cutsA):
        for c in cutsA:
            good[max(0, c - 4):min(n, c + 5)] = False
    if len(cutsB):
        for c in cutsB:
            good[max(0, c - 4):min(n, c + 5)] = False
    if good.sum() > 100:
        pal, dal = line_positions(sa, good, maxn=24)
        pbl, dbl = line_positions(sb, good, maxn=24)
        for p in vote_candidates(pal, dal, pbl, dbl):
            if all(abs(p - u) >= 3.0 for u in cands):
                cands.append(p)

    # Keep the dominant standard start plus a few distinct alternatives.
    uniq = []
    for p in cands:
        if not np.isfinite(p):
            continue
        if all(abs(p - u) >= 2.5 for u in uniq):
            uniq.append(float(np.clip(p, -90.0, 90.0)))
        if len(uniq) >= 4:
            break
    if not uniq:
        uniq = [0.0]

    # Put the standard peak first.
    i0 = min(range(len(uniq)), key=lambda i: abs(uniq[i] - base_start))
    uniq[0], uniq[i0] = uniq[i0], uniq[0]

    results = []
    for v0 in uniq:
        results.append(solve(Ac, Bc, T, v0, deg=DEG))

    if len(results) == 1 or results[0][1] is None:
        v = results[0][0]
        if not np.isfinite(v):
            v = base_start
        return float(np.clip(v, -90.0, 90.0) * STEP)

    scores = score_results(results)
    base_v = results[0][0]
    base_s = scores[0]
    best_i = 0
    best_s = base_s
    for i in range(1, len(results)):
        if results[i][1] is None:
            continue
        if abs(results[i][0] - base_v) < 0.04:
            continue
        if scores[i] < best_s:
            best_s = scores[i]
            best_i = i

    v = base_v
    # Require a clear improvement so ordinary windows retain the proven fit.
    if best_i != 0 and best_s < base_s - (0.025 + 0.01 * abs(base_s)):
        v = results[best_i][0]

    if not np.isfinite(v):
        v = base_v if np.isfinite(base_v) else 0.0
    return float(np.clip(v, -90.0, 90.0) * STEP)
