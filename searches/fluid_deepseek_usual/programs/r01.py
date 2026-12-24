import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize
from numpy.lib.stride_tricks import sliding_window_view

R = 9
C0 = 64
S24 = 52
S40 = 44
YY24, XX24 = np.mgrid[S24:S24 + 24, S24:S24 + 24].astype(float)
YY40, XX40 = np.mgrid[S40:S40 + 40, S40:S40 + 40].astype(float)


def _prep(I, G):
    c = np.asarray(I, float) - np.asarray(G, float)
    return nd.gaussian_filter(c, 0.65) - nd.gaussian_filter(c, 2.8)


def _score_table(a, b, start, size):
    ap = a[start:start + size, start:start + size]
    ac = ap - ap.mean()
    sa = float((ac * ac).sum()) + 1e-9
    lo = start - R
    hi = start + size + R
    reg = b[lo:hi, lo:hi]
    win = sliding_window_view(reg, (size, size))
    num = np.tensordot(win, ac, axes=([2, 3], [0, 1]))
    s1 = win.sum(axis=(2, 3))
    s2 = np.einsum('ijkl,ijkl->ij', win, win)
    var = np.maximum(s2 - s1 * s1 / float(size * size), 0.0)
    den = np.sqrt(sa * var + 1e-12)
    return num / den


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)
    bs = nd.spline_filter(b, order=3, mode='nearest')

    t24 = _score_table(a, b, S24, 24)
    t40 = _score_table(a, b, S40, 40)

    a24 = a[S24:S24 + 24, S24:S24 + 24]
    ac24 = a24 - a24.mean()
    sa24 = float((ac24 * ac24).sum()) + 1e-9
    a40 = a[S40:S40 + 40, S40:S40 + 40]
    ac40 = a40 - a40.mean()
    sa40 = float((ac40 * ac40).sum()) + 1e-9

    def ncc_at(p, yy, xx, ac, sa):
        u, v = float(p[0]), float(p[1])
        if abs(u) > 9.5 or abs(v) > 9.5:
            return -2.0
        bp = nd.map_coordinates(bs, [yy + v, xx + u], order=3,
                                mode='nearest', prefilter=False)
        bc = bp - bp.mean()
        return float((ac * bc).sum() / np.sqrt(sa * float((bc * bc).sum()) + 1e-12))

    def obj24(p):
        if abs(p[0]) > 9.5 or abs(p[1]) > 9.5:
            return 10.0
        return -ncc_at(p, YY24, XX24, ac24, sa24)

    comb = t24 + 0.35 * t40
    peaks = (comb == nd.maximum_filter(comb, size=3, mode='nearest'))
    ii, jj = np.nonzero(peaks)
    order = np.argsort(-comb[ii, jj])
    cand = [(int(ii[k]), int(jj[k])) for k in order[:4]]

    p24 = (t24 == nd.maximum_filter(t24, size=3, mode='nearest'))
    i2, j2 = np.nonzero(p24)
    if len(i2):
        k = int(np.argmax(t24[i2, j2]))
        q = (int(i2[k]), int(j2[k]))
        if q not in cand:
            cand.append(q)
    if not cand:
        i, j = np.unravel_index(np.argmax(comb), comb.shape)
        cand = [(int(i), int(j))]

    results = []
    for i, j in cand[:5]:
        u0 = j - R + _parab(t24[i, j - 1], t24[i, j], t24[i, j + 1]) if 0 < j < 18 else j - R
        v0 = i - R + _parab(t24[i - 1, j], t24[i, j], t24[i + 1, j]) if 0 < i < 18 else i - R
        simplex = np.array([[u0, v0], [u0 + 0.32, v0], [u0, v0 + 0.32]], float)
        res = minimize(obj24, np.array([u0, v0], float), method='Nelder-Mead',
                       options={'initial_simplex': simplex, 'xatol': 2e-3,
                                'fatol': 1e-4, 'maxiter': 42})
        p = np.clip(res.x, -8.5, 8.5)
        j24 = ncc_at(p, YY24, XX24, ac24, sa24)
        j40 = ncc_at(p, YY40, XX40, ac40, sa40)
        results.append((j24 + 0.10 * j40, j24, p))

    results.sort(key=lambda z: z[0], reverse=True)
    p = results[0][2]
    u, v = float(p[0]), float(p[1])
    r = np.hypot(u, v)
    if r > 8.0:
        u *= 8.0 / r
        v *= 8.0 / r
    return u, v
