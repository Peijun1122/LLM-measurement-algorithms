import numpy as np
from scipy import ndimage as nd

_S = 52
_N = 24
_R2 = 8.75 ** 2

_YY, _XX = np.mgrid[_S:_S + _N, _S:_S + _N].astype(float)
_YF = _YY.ravel()
_XF = _XX.ravel()


def _detect(img, y0, y1, x0, x1, kmax):
    sub = nd.gaussian_filter(img[y0:y1, x0:x1], 0.7)
    h, w = sub.shape
    mx = nd.maximum_filter(sub, size=3, mode='nearest')
    ii, jj = np.nonzero(sub == mx)
    if len(ii) == 0:
        return np.zeros((0, 2), dtype=float)
    vals = sub[ii, jj]
    order = np.argsort(-vals)[:kmax]
    out = []
    for q in order:
        i, j = int(ii[q]), int(jj[q])
        c = float(sub[i, j])
        dy = dx = 0.0
        if 0 < i < h - 1:
            u = float(sub[i - 1, j]); d = float(sub[i + 1, j])
            den = u - 2.0 * c + d
            if abs(den) > 1e-9:
                dy = float(np.clip(0.5 * (u - d) / den, -0.5, 0.5))
        if 0 < j < w - 1:
            l = float(sub[i, j - 1]); r = float(sub[i, j + 1])
            den = l - 2.0 * c + r
            if abs(den) > 1e-9:
                dx = float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
        out.append((y0 + i + dy, x0 + j + dx))
    return np.asarray(out, dtype=float)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a = A - G
    b = B - G

    # Cubic-spline interpolant of the background-subtracted second frame.
    bs = nd.spline_filter(b, order=3, mode='nearest')

    a24 = a[_S:_S + _N, _S:_S + _N]
    ac = a24 - a24.mean()
    acf = ac.ravel()
    sa = float(np.dot(acf, acf)) + 1e-12

    def exact(shifts):
        shifts = np.asarray(shifts, dtype=float)
        if shifts.ndim == 1:
            shifts = shifts[None, :]
        if len(shifts) == 0:
            return np.zeros(0, dtype=float)
        u = shifts[:, 0]
        v = shifts[:, 1]
        yy = _YF[None, :] + v[:, None]
        xx = _XF[None, :] + u[:, None]
        bp = nd.map_coordinates(bs, [yy, xx], order=3,
                                mode='nearest', prefilter=False)
        bp -= bp.mean(axis=1, keepdims=True)
        num = bp @ acf
        sb = np.einsum('ij,ij->i', bp, bp)
        val = num / np.sqrt(sa * sb + 1e-12)
        bad = (u * u + v * v) > (_R2 + 1e-9)
        val[bad] = -2.0
        return val

    # Candidate shifts: complete integer grid plus particle-pair votes.
    uv = []
    for v in range(-9, 10):
        for u in range(-9, 10):
            if u * u + v * v <= _R2 + 0.9:
                uv.append((float(u), float(v)))
    uv.append((0.0, 0.0))

    # A particles only from the central 24x24; B particles from its shifted halo.
    pa = _detect(a, _S, _S + _N, _S, _S + _N, 18)
    pb = _detect(b, _S - 10, _S + _N + 10, _S - 10, _S + _N + 10, 32)
    if len(pa) and len(pb):
        dy = pb[:, 0][None, :] - pa[:, 0][:, None]
        dx = pb[:, 1][None, :] - pa[:, 1][:, None]
        m = (dx * dx + dy * dy) <= (_R2 + 0.25)
        if np.any(m):
            uv.extend(np.column_stack([dx[m], dy[m]]).tolist())

    cand = np.asarray(uv, dtype=float)
    # Remove near-duplicates while preserving tenths of a pixel.
    key = np.round(cand * 20.0).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    cand = cand[np.sort(idx)]

    # Exact objective at every proposed shift; keep separated best basins.
    sc = exact(cand)
    order = np.argsort(-sc)
    seeds = []
    for q in order:
        u = float(cand[q, 0]); v = float(cand[q, 1])
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.24 ** 2 for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 16:
            break
    if not seeds:
        seeds = [(0.0, 0.0)]
    cur = np.asarray(seeds, dtype=float)

    # Batched coarse-to-fine continuation on the exact cubic-spline NCC.
    schedule = ((0.50, 12), (0.18, 8), (0.065, 5),
                (0.023, 4), (0.008, 3), (0.0028, 2))
    for step, keep in schedule:
        K = len(cur)
        d = np.array([-step, 0.0, step])
        oy, ox = np.meshgrid(d, d, indexing='ij')
        delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
        sh = cur[:, None, :] + delta[None, :, :]
        val = exact(sh.reshape(-1, 2)).reshape(K, -1)
        take = np.argmax(val, axis=1)
        cur = sh[np.arange(K), take]
        cs = val[np.arange(K), take]
        ord2 = np.argsort(-cs)[:keep]
        cur = cur[ord2]

    best = cur[0].copy()

    # Tight final 5x5 polish around the winner.
    d = (np.arange(5, dtype=float) - 2.0) * 0.00035
    oy, ox = np.meshgrid(d, d, indexing='ij')
    polish = np.stack([ox.ravel(), oy.ravel()], axis=1)
    sh = best[None, :] + polish
    val = exact(sh)
    best = sh[int(np.argmax(val))]

    r = float(np.hypot(best[0], best[1]))
    if r > 8.75:
        best *= 8.75 / r
    return float(best[0]), float(best[1])
