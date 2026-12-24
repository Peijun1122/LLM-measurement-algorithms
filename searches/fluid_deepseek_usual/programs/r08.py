import numpy as np
from scipy import ndimage as nd

_S = 52
_N = 24
_RADIUS = 9.0
_R2 = _RADIUS * _RADIUS

_YY, _XX = np.mgrid[_S:_S + _N, _S:_S + _N].astype(float)
_YF = _YY.ravel()
_XF = _XX.ravel()


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    a = A - G
    b = B - G

    a24 = a[_S:_S + _N, _S:_S + _N]
    ac = a24 - a24.mean()
    acf = ac.ravel()
    sa = float(np.dot(acf, acf)) + 1e-12

    # Cubic-spline interpolant of the background-subtracted second image.
    bs = nd.spline_filter(b, order=3, mode='nearest')

    def ncc(shifts):
        u = shifts[:, 0]
        v = shifts[:, 1]
        yy = _YF[None, :] + v[:, None]
        xx = _XF[None, :] + u[:, None]
        bp = nd.map_coordinates(bs, [yy, xx], order=3,
                                mode='nearest', prefilter=False)
        bp = bp - bp.mean(axis=1, keepdims=True)
        num = bp @ acf
        den = np.sqrt(sa * np.einsum('ij,ij->i', bp, bp) + 1e-12)
        val = num / den
        bad = (u * u + v * v) > (_R2 + 1e-9)
        val[bad] = -2.0
        return val

    # Dense exact evaluation of the true NCC field on the physical disk.
    offs = np.arange(-_RADIUS, _RADIUS + 1e-6, 0.5)
    U, V = np.meshgrid(offs, offs, indexing='xy')
    uu = U.ravel()
    vv = V.ravel()
    mask = (uu * uu + vv * vv) <= (_R2 + 1e-9)
    pts = np.stack([uu[mask], vv[mask]], axis=1)
    vals = ncc(pts)

    m = len(offs)
    score = np.full(m * m, -2.0, dtype=float)
    score[mask] = vals
    score = score.reshape(m, m)
    disk = mask.reshape(m, m)

    mx = nd.maximum_filter(score, size=3, mode='constant', cval=-2.0)
    ii, jj = np.nonzero(disk & (score == mx) & (score > -1.95))
    if len(ii) == 0:
        k = int(np.argmax(np.where(disk, score, -2.0)))
        i, j = divmod(k, m)
        start = np.array([[offs[j], offs[i]]], dtype=float)
    else:
        order = np.argsort(-score[ii, jj])[:14]
        start = np.stack([offs[jj[order]], offs[ii[order]]], axis=1).astype(float)

    # Batched coarse-to-fine 5x5 refinement around every good local maximum.
    cur = start
    for h in (0.19, 0.048, 0.012, 0.003):
        d = (np.arange(5, dtype=float) - 2.0) * h
        oy, ox = np.meshgrid(d, d, indexing='ij')
        delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
        sh = cur[:, None, :] + delta[None, :, :]
        sc = ncc(sh.reshape(-1, 2)).reshape(len(cur), -1)
        take = np.argmax(sc, axis=1)
        cur = sh[np.arange(len(cur)), take]

    sc = ncc(cur)
    best = cur[int(np.argmax(sc))].copy()

    # Final tight polish.
    d = (np.arange(5, dtype=float) - 2.0) * 0.00075
    oy, ox = np.meshgrid(d, d, indexing='ij')
    sh = best[None, :] + np.stack([ox.ravel(), oy.ravel()], axis=1)
    sc = ncc(sh)
    best = sh[int(np.argmax(sc))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RADIUS:
        best *= _RADIUS / r
    return float(best[0]), float(best[1])
