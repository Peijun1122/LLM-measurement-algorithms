import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

# Exact central-24 background-subtracted spline NCC, global basin search,
# progressive pruning only after coarse basins are resolved.

_S = 52
_N = 24
_R = 9
_RMAX = 8.8
_R2 = _RMAX * _RMAX

_YY, _XX = np.mgrid[_S:_S + _N, _S:_S + _N].astype(float)
_YF = _YY.ravel()
_XF = _XX.ravel()


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))


def _box_sums(M, size):
    h, w = M.shape
    cs = np.zeros((h + 1, w + 1), dtype=float)
    cs[1:, 1:] = M.cumsum(0).cumsum(1)
    hy, hx = h - size + 1, w - size + 1
    return (cs[size:size + hy, size:size + hx]
            - cs[0:hy, size:size + hx]
            - cs[size:size + hy, 0:hx]
            + cs[0:hy, 0:hx])


def _table(a, b, size):
    s0 = 64 - size // 2
    ap = a[s0:s0 + size, s0:s0 + size]
    ac = ap - ap.mean()
    sa = float(np.dot(ac.ravel(), ac.ravel())) + 1e-12
    reg = b[s0 - _R:s0 + size + _R, s0 - _R:s0 + size + _R]
    win = sliding_window_view(reg, (size, size))
    num = np.tensordot(win, ac, axes=([2, 3], [0, 1]))
    s1 = _box_sums(reg, size)
    s2 = _box_sums(reg * reg, size)
    var = np.maximum(s2 - s1 * s1 / float(size * size), 0.0)
    t = num / np.sqrt(sa * var + 1e-12)
    return np.nan_to_num(t, nan=-2.0, posinf=-2.0, neginf=-2.0)


def _peaks(t, nmax):
    mx = nd.maximum_filter(t, size=3, mode='nearest')
    ii, jj = np.nonzero(t == mx)
    if len(ii) == 0:
        return []
    order = np.argsort(-t[ii, jj])[:nmax]
    out = []
    h, w = t.shape
    for q in order:
        i, j = int(ii[q]), int(jj[q])
        if 0 < i < h - 1 and 0 < j < w - 1:
            du = _parab(t[i, j - 1], t[i, j], t[i, j + 1])
            dv = _parab(t[i - 1, j], t[i, j], t[i + 1, j])
        else:
            du = dv = 0.0
        out.append((float(j - _R + du), float(i - _R + dv)))
    return out


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    a = A - G
    b = B - G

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

    # Multi-aperture correlation atlas, exact at integer shifts.
    t24 = _table(a, b, 24)
    t32 = _table(a, b, 32)
    t44 = _table(a, b, 44)
    comb = t24 + 0.25 * t32 + 0.10 * t44

    raw = []
    raw.extend(_peaks(t24, 6))
    raw.extend(_peaks(comb, 4))
    raw.extend(_peaks(t44, 2))

    # Full-window coherent peak with parabolic sub-pixel location.
    aw = a - a.mean()
    bw = b - b.mean()
    c = np.fft.fftshift(np.fft.irfft2(
        np.conj(np.fft.rfft2(aw)) * np.fft.rfft2(bw), s=(128, 128)))
    sub = c[64 - _R:64 + _R + 1, 64 - _R:64 + _R + 1]
    bi, bj = np.unravel_index(np.argmax(sub), sub.shape)
    fu = fv = 0.0
    if 0 < bi < 2 * _R and 0 < bj < 2 * _R:
        fu = _parab(sub[bi, bj - 1], sub[bi, bj], sub[bi, bj + 1])
        fv = _parab(sub[bi - 1, bj], sub[bi, bj], sub[bi + 1, bj])
    raw.append((float(bj - _R + fu), float(bi - _R + fv)))
    raw.append((0.0, 0.0))

    cand = np.asarray(raw, dtype=float)
    if len(cand) == 0:
        cand = np.zeros((1, 2), dtype=float)
    rr = np.hypot(cand[:, 0], cand[:, 1])
    over = rr > _RMAX
    if np.any(over):
        cand[over] *= (_RMAX / rr[over])[:, None]

    # Score proposals on the exact objective and keep separated basins.
    sc0 = exact(cand)
    order = np.argsort(-sc0)
    seeds = []
    for q in order:
        u, v = float(cand[q, 0]), float(cand[q, 1])
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.35 ** 2
               for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 8:
            break
    if not seeds:
        seeds = [(0.0, 0.0)]
    cur = np.asarray(seeds, dtype=float)

    # Keep all eight basins through the first two coarse stages;
    # prune progressively only once the basins are resolved.
    schedule = ((0.48, 8), (0.15, 6), (0.047, 6),
                (0.015, 4), (0.0048, 2), (0.0016, 1))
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
        if len(cur) > keep:
            cur = cur[np.argsort(-cs)[:keep]]

    best = cur[0].copy()

    # Tight final polish, covering the residual of the 0.0016 px pass.
    d = (np.arange(5, dtype=float) - 2.0) * 0.0004
    oy, ox = np.meshgrid(d, d, indexing='ij')
    polish = np.stack([ox.ravel(), oy.ravel()], axis=1)
    sh = best[None, :] + polish
    val = exact(sh)
    best = sh[int(np.argmax(val))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RMAX:
        best *= _RMAX / r
    return float(best[0]), float(best[1])
