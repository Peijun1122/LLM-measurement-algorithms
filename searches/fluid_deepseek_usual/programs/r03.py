import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize
from numpy.lib.stride_tricks import sliding_window_view

R = 9                 # integer search radius
L = 2 * R + 1
S24 = 52              # 24x24 centred on 63.5
YY, XX = np.mgrid[S24:S24 + 24, S24:S24 + 24].astype(float)
RMAX = 8.3


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))


def _boxsum(M, size):
    H = size + L - 1
    cs = np.zeros((H + 1, H + 1), dtype=float)
    cs[1:, 1:] = M.cumsum(0).cumsum(1)
    return (cs[size:size + L, size:size + L] - cs[0:L, size:size + L]
            - cs[size:size + L, 0:L] + cs[0:L, 0:L])


def _ncc_table(a, b, S, size):
    ap = a[S:S + size, S:S + size]
    ac = ap - ap.mean()
    sa = float((ac * ac).sum()) + 1e-9
    lo = S - R
    reg = b[lo:S + size + R, lo:S + size + R]
    win = sliding_window_view(reg, (size, size))
    num = np.tensordot(win, ac, axes=([2, 3], [0, 1]))
    s1 = _boxsum(reg, size)
    s2 = _boxsum(reg * reg, size)
    var = np.maximum(s2 - s1 * s1 / float(size * size), 0.0)
    return num / np.sqrt(sa * var + 1e-12)


def _peaks(t, n):
    mx = nd.maximum_filter(t, size=3, mode='nearest')
    ii, jj = np.nonzero(t == mx)
    if len(ii) == 0:
        return []
    o = np.argsort(-t[ii, jj])[:n]
    out = []
    for q in o:
        i, j = int(ii[q]), int(jj[q])
        if 0 < i < t.shape[0] - 1 and 0 < j < t.shape[1] - 1:
            du = _parab(t[i, j - 1], t[i, j], t[i, j + 1])
            dv = _parab(t[i - 1, j], t[i, j], t[i + 1, j])
        else:
            du = dv = 0.0
        out.append((j - R + du, i - R + dv))
    return out


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    a = A - G
    b = B - G

    # Coarse integer correlation tables on the exact background-subtracted
    # central region and two wider regions (propose shear/sparse-flow basins).
    t24 = _ncc_table(a, b, S24, 24)
    t32 = _ncc_table(a, b, 48, 32)
    t44 = _ncc_table(a, b, 42, 44)
    comb = t24 + 0.25 * t32 + 0.10 * t44

    cands = []

    def add(u, v):
        if not (np.isfinite(u) and np.isfinite(v)):
            return
        r = np.hypot(u, v)
        if r > RMAX:
            u *= RMAX / r
            v *= RMAX / r
        for cu, cv in cands:
            if (cu - u) ** 2 + (cv - v) ** 2 < 0.55 ** 2:
                return
        cands.append((float(u), float(v)))

    for u, v in _peaks(t24, 5):
        add(u, v)
    for u, v in _peaks(comb, 3):
        add(u, v)

    # Full-window normalised correlation candidate (helps when the very centre
    # is sparse/dim but the surrounding particles share a common motion).
    aw = a - a.mean()
    bw = b - b.mean()
    c = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(aw)) * np.fft.rfft2(bw), s=(128, 128)))
    h = 64
    win = c[h - R:h + R + 1, h - R:h + R + 1]
    i, j = np.unravel_index(np.argmax(win), win.shape)
    add(float(j - R), float(i - R))
    add(0.0, 0.0)
    cands = cands[:8]

    # Continuous refinement of the actual judge-style NCC on the central 24x24.
    bs = nd.spline_filter(b, order=3, mode='nearest')
    a24 = a[S24:S24 + 24, S24:S24 + 24]
    ac = a24 - a24.mean()
    sa = float((ac * ac).sum()) + 1e-9

    def ncc(u, v):
        bp = nd.map_coordinates(bs, [YY + v, XX + u], order=3,
                                mode='nearest', prefilter=False)
        bc = bp - bp.mean()
        return float((ac * bc).sum() / np.sqrt(sa * float((bc * bc).sum()) + 1e-12))

    def obj(p):
        u, v = float(p[0]), float(p[1])
        r = np.hypot(u, v)
        pen = 0.0
        if r > RMAX:
            pen = 0.05 * (r - RMAX)
            u *= RMAX / r
            v *= RMAX / r
        return -ncc(u, v) + pen

    best_sc = -2.0
    best_p = np.array(cands[0], float)
    for u0, v0 in cands:
        su = 0.30 if u0 < RMAX - 0.5 else -0.30
        sv = 0.30 if v0 < RMAX - 0.5 else -0.30
        simp = np.array([[u0, v0], [u0 + su, v0], [u0, v0 + sv]], float)
        res = minimize(obj, np.array([u0, v0], float), method='Nelder-Mead',
                       options={'initial_simplex': simp, 'xatol': 1e-3,
                                'fatol': 1e-5, 'maxiter': 42})
        p = np.asarray(res.x, float)
        r = np.hypot(p[0], p[1])
        if r > RMAX:
            p *= RMAX / r
        sc = ncc(p[0], p[1])
        if sc > best_sc:
            best_sc = sc
            best_p = p

    # Final short local polish from a tight simplex.
    u0, v0 = float(best_p[0]), float(best_p[1])
    simp = np.array([[u0, v0], [u0 + 0.08, v0], [u0, v0 + 0.08]], float)
    res = minimize(obj, np.array([u0, v0], float), method='Nelder-Mead',
                   options={'initial_simplex': simp, 'xatol': 3e-4,
                            'fatol': 1e-6, 'maxiter': 30})
    p = np.asarray(res.x, float)
    r = np.hypot(p[0], p[1])
    if r > RMAX:
        p *= RMAX / r
    if ncc(p[0], p[1]) < best_sc:
        p = best_p
    return float(p[0]), float(p[1])
