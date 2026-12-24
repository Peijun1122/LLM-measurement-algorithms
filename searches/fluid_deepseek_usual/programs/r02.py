import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize
from numpy.lib.stride_tricks import sliding_window_view

RMAX = 8.2
CEN = 63.5
S24 = 52
S40 = 44
YY24, XX24 = np.mgrid[S24:S24 + 24, S24:S24 + 24].astype(float)


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))


def _clean_grid(U, V, Q):
    foot = np.ones((3, 3), dtype=float)
    foot[1, 1] = 0.0
    qmed = float(np.median(Q))
    out = []
    for W in (U, V):
        med = nd.median_filter(W, footprint=foot, mode='nearest')
        dev = np.abs(W - med)
        mad = float(np.median(dev))
        thr = max(1.8, 4.0 * mad + 0.4)
        bad = (dev > thr) & (Q < qmed + 0.12)
        out.append(np.where(bad, med, W))
    return out[0], out[1]


def _grid_flow(a, b):
    # Overlapping, smoothly weighted FFT correlation patches over the whole image.
    n = 8
    w = 40
    R = 9
    cen = np.linspace(20.0, 108.0, n)
    lo = np.rint(cen - w / 2.0).astype(int)
    lo = np.clip(lo, 0, 128 - w)

    win1 = 0.20 + 0.80 * np.hanning(w)
    win = np.outer(win1, win1)
    ws = win.sum()

    P = np.empty((n * n, w, w), dtype=float)
    Q = np.empty((n * n, w, w), dtype=float)
    k = 0
    for y0 in lo:
        for x0 in lo:
            p = a[y0:y0 + w, x0:x0 + w].astype(float)
            q = b[y0:y0 + w, x0:x0 + w].astype(float)
            p = (p - (p * win).sum() / ws) * win
            q = (q - (q * win).sum() / ws) * win
            P[k] = p
            Q[k] = q
            k += 1

    fp = np.fft.rfft2(P)
    fq = np.fft.rfft2(Q)
    c = np.fft.fftshift(np.fft.irfft2(np.conj(fp) * fq, s=(w, w)), axes=(1, 2))
    h = w // 2
    S = c[:, h - R:h + R + 1, h - R:h + R + 1]
    L = 2 * R + 1
    idx = S.reshape(n * n, -1).argmax(axis=1)
    pi = idx // L
    pj = idx % L
    pi = np.clip(pi, 1, L - 2)
    pj = np.clip(pj, 1, L - 2)
    ar = np.arange(n * n)
    m = S[ar, pi, pj]
    sx = _parab(S[ar, pi, pj - 1], m, S[ar, pi, pj + 1])
    sy = _parab(S[ar, pi - 1, pj], m, S[ar, pi + 1, pj])
    # vectorised parabola correction
    denx = S[ar, pi, pj - 1] - 2.0 * m + S[ar, pi, pj + 1]
    deny = S[ar, pi - 1, pj] - 2.0 * m + S[ar, pi + 1, pj]
    fx = np.where(denx < -1e-12, 0.5 * (S[ar, pi, pj - 1] - S[ar, pi, pj + 1]) / np.where(denx < -1e-12, denx, -1.0), 0.0)
    fy = np.where(deny < -1e-12, 0.5 * (S[ar, pi - 1, pj] - S[ar, pi + 1, pj]) / np.where(deny < -1e-12, deny, -1.0), 0.0)
    fx = np.clip(fx, -0.6, 0.6)
    fy = np.clip(fy, -0.6, 0.6)

    U = (pj - R + fx).reshape(n, n)
    V = (pi - R + fy).reshape(n, n)
    eP = np.einsum('kij,kij->k', P, P)
    eQ = np.einsum('kij,kij->k', Q, Q)
    qual = (m / np.sqrt(eP * eQ + 1e-12)).reshape(n, n)
    U, V = _clean_grid(U, V, qual)
    return U, V, cen


def _particles(D):
    S = nd.gaussian_filter(D, 0.70)
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-9
    thr = med + max(1.8 * sig, 1e-7)
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    yy, xx = np.nonzero((S == mx) & (S > thr))
    if len(yy) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    strength = S[yy, xx] - med
    if len(yy) > 1200:
        o = np.argsort(-strength)[:1200]
        yy = yy[o]
        xx = xx[o]
        strength = strength[o]

    P = np.pad(S, 1, mode='edge')
    Y = yy + 1
    X = xx + 1
    sw = np.zeros(len(yy))
    sy = np.zeros(len(yy))
    sx = np.zeros(len(yy))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            v = np.maximum(P[Y + dy, X + dx] - med, 0.0)
            sw += v
            sy += v * dy
            sx += v * dx
    oy = np.where(sw > 1e-12, sy / np.maximum(sw, 1e-12), 0.0)
    ox = np.where(sw > 1e-12, sx / np.maximum(sw, 1e-12), 0.0)
    oy = np.clip(oy, -0.75, 0.75)
    ox = np.clip(ox, -0.75, 0.75)
    pos = np.stack([yy + oy, xx + ox], axis=1)
    for _ in range(6):
        pass
    return pos, strength


def _match_and_fit(pa, pb, U, V, cen):
    if len(pa) < 5 or len(pb) < 5:
        return None
    c0 = float(cen[0])
    dc = float(cen[1] - cen[0])

    ay = pa[:, 0]
    ax = pa[:, 1]
    rr = (ay - CEN) ** 2 + (ax - CEN) ** 2
    take = rr <= 58.0 ** 2
    if take.sum() < 5:
        return None
    pa_use = pa[take]
    ay = pa_use[:, 0]
    ax = pa_use[:, 1]

    ri = (ay - c0) / dc
    ci = (ax - c0) / dc
    pv = nd.map_coordinates(V, [ri, ci], order=1, mode='nearest')
    pu = nd.map_coordinates(U, [ri, ci], order=1, mode='nearest')
    pred = np.stack([ay + pv, ax + pu], axis=1)

    # keep possible partners near the centre
    br = (pb[:, 0] - CEN) ** 2 + (pb[:, 1] - CEN) ** 2
    pb_use = pb[br <= 70.0 ** 2]
    if len(pb_use) < 3:
        return None

    tol = 2.35
    nb = len(pb_use)
    na = len(pred)
    ix_a = []
    ix_b = []
    ds = []
    for s in range(0, na, 128):
        e = min(na, s + 128)
        d2 = ((pred[s:e, 0:1] - pb_use[None, :, 0]) ** 2 +
              (pred[s:e, 1:2] - pb_use[None, :, 1]) ** 2)
        j = np.argmin(d2, axis=1)
        rows = np.arange(e - s)
        dd = np.sqrt(d2[rows, j])
        kp = np.nonzero(dd < tol)[0]
        ix_a.extend((kp + s).tolist())
        ix_b.extend(j[kp].tolist())
        ds.extend(dd[kp].tolist())

    if len(ix_a) < 5:
        return None
    ix_a = np.asarray(ix_a)
    ix_b = np.asarray(ix_b)
    ds = np.asarray(ds)

    # each B particle used at most once: keep the closest A match
    order = np.argsort(ds)
    seen = set()
    keep = []
    for q in order:
        j = int(ix_b[q])
        if j not in seen:
            seen.add(j)
            keep.append(q)
    keep = np.asarray(keep, dtype=int)
    ia = ix_a[keep]
    ib = ix_b[keep]

    Apos = pa_use[ia]
    Bpos = pb_use[ib]
    du = Bpos[:, 1] - Apos[:, 1]
    dv = Bpos[:, 0] - Apos[:, 0]
    mag = np.hypot(du, dv)
    ok = mag <= 9.5
    if ok.sum() < 5:
        return None
    Apos = Apos[ok]
    Bpos = Bpos[ok]
    du = du[ok]
    dv = dv[ok]

    my = 0.5 * (Apos[:, 0] + Bpos[:, 0])
    mx = 0.5 * (Apos[:, 1] + Bpos[:, 1])
    r2 = (my - CEN) ** 2 + (mx - CEN) ** 2
    near = r2 <= 30.0 ** 2
    sig = 19.0 if near.sum() >= 12 else 32.0
    w0 = np.exp(-r2 / (2.0 * sig * sig)) + 1e-4

    n = len(du)
    if n >= 8:
        X = np.stack([np.ones(n), (mx - CEN) / 25.0, (my - CEN) / 25.0], axis=1)
    else:
        X = np.ones((n, 1))

    w = w0.copy()
    bu = np.zeros(X.shape[1])
    bv = np.zeros(X.shape[1])
    for _ in range(4):
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        bu = np.linalg.lstsq(Xw, du * sw, rcond=None)[0]
        bv = np.linalg.lstsq(Xw, dv * sw, rcond=None)[0]
        ru = du - X @ bu
        rv = dv - X @ bv
        res = np.hypot(ru, rv)
        w = w0 / (1.0 + (res / 0.8) ** 2)

    u = float(bu[0])
    v = float(bv[0])
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    if u * u + v * v > 9.5 ** 2:
        return None
    return u, v


def _score_table(a, b, start, size, R=10):
    ap = a[start:start + size, start:start + size]
    ac = ap - ap.mean()
    sa = float((ac * ac).sum()) + 1e-9
    lo = start - R
    reg = b[lo:start + size + R, lo:start + size + R]
    win = sliding_window_view(reg, (size, size))
    num = np.tensordot(win, ac, axes=([2, 3], [0, 1]))
    s1 = win.sum(axis=(2, 3))
    s2 = np.einsum('ijkl,ijkl->ij', win, win)
    var = np.maximum(s2 - s1 * s1 / float(size * size), 0.0)
    return num / np.sqrt(sa * var + 1e-12)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    a = A - G
    b = B - G

    bs = nd.spline_filter(b, order=3, mode='nearest')
    a24 = a[S24:S24 + 24, S24:S24 + 24]
    ac = a24 - a24.mean()
    sa = float((ac * ac).sum()) + 1e-9

    def ncc24(u, v, eval_only=False):
        if not (np.isfinite(u) and np.isfinite(v)):
            return -2.0
        if u * u + v * v > RMAX * RMAX + 0.36:
            return -2.0
        bp = nd.map_coordinates(bs, [YY24 + v, XX24 + u], order=3,
                                mode='nearest', prefilter=False)
        bc = bp - bp.mean()
        den = np.sqrt(sa * float((bc * bc).sum()) + 1e-12)
        return float((ac * bc).sum() / den)

    def objective(p):
        u, v = float(p[0]), float(p[1])
        r2 = u * u + v * v
        if r2 > RMAX * RMAX:
            return 10.0 + np.sqrt(r2) - RMAX
        return -ncc24(u, v)

    # Particle-level estimate guided by a wide coarse field.
    U, V, cen = _grid_flow(a, b)
    c0 = float(cen[0])
    dc = float(cen[1] - cen[0])
    ci = (CEN - c0) / dc
    u_grid = float(nd.map_coordinates(U, [[ci], [ci]], order=1, mode='nearest')[0])
    v_grid = float(nd.map_coordinates(V, [[ci], [ci]], order=1, mode='nearest')[0])

    pa, _ = _particles(a)
    pb, _ = _particles(b)
    p_part = _match_and_fit(pa, pb, U, V, cen)

    # Raw integer-shift correlation candidates, central 24 and wider 40.
    t24 = _score_table(a, b, S24, 24, 10)
    t40 = _score_table(a, b, S40, 40, 10)
    comb = t24 + 0.30 * t40

    cands = []

    def add(u, v):
        if not (np.isfinite(u) and np.isfinite(v)):
            return
        r = np.hypot(u, v)
        if r > RMAX:
            u *= RMAX / r
            v *= RMAX / r
        for cu, cv in cands:
            if (cu - u) ** 2 + (cv - v) ** 2 < 0.45 ** 2:
                return
        cands.append((float(u), float(v)))

    if p_part is not None:
        add(p_part[0], p_part[1])
    add(u_grid, v_grid)

    def peak_list(tab, comb_tab, k):
        pk = (comb_tab == nd.maximum_filter(comb_tab, size=3, mode='nearest'))
        ii, jj = np.nonzero(pk)
        if len(ii) == 0:
            ii, jj = np.array([tab.shape[0] // 2]), np.array([tab.shape[1] // 2])
        o = np.argsort(-comb_tab[ii, jj])[:k]
        out = []
        for q in o:
            i = int(ii[q])
            j = int(jj[q])
            if 0 < i < tab.shape[0] - 1 and 0 < j < tab.shape[1] - 1:
                du = _parab(tab[i, j - 1], tab[i, j], tab[i, j + 1])
                dv = _parab(tab[i - 1, j], tab[i, j], tab[i + 1, j])
            else:
                du = dv = 0.0
            out.append((j - 10 + du, i - 10 + dv))
        return out

    for u, v in peak_list(t24, comb, 4):
        add(u, v)
    for u, v in peak_list(t24, t24, 2):
        add(u, v)

    if not cands:
        cands = [(0.0, 0.0)]

    # Continuous refinement of the actual background-subtracted central NCC.
    best_score = -10.0
    best_p = np.array(cands[0], dtype=float)
    for u0, v0 in cands[:7]:
        su = 0.28 if u0 < RMAX - 0.4 else -0.28
        sv = 0.28 if v0 < RMAX - 0.4 else -0.28
        simplex = np.array([[u0, v0], [u0 + su, v0], [u0, v0 + sv]], dtype=float)
        res = minimize(objective, np.array([u0, v0], float), method='Nelder-Mead',
                       options={'initial_simplex': simplex, 'xatol': 1.5e-3,
                                'fatol': 1e-4, 'maxiter': 40})
        p = np.asarray(res.x, float)
        r = np.hypot(p[0], p[1])
        if r > RMAX:
            p *= RMAX / r
        sc = ncc24(p[0], p[1])
        if sc > best_score:
            best_score = sc
            best_p = p

    u, v = float(best_p[0]), float(best_p[1])
    r = np.hypot(u, v)
    if r > 8.0:
        u *= 8.0 / r
        v *= 8.0 / r
    return u, v
