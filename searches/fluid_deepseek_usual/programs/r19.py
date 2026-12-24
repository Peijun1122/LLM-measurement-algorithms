import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

# Exact central-24 background-subtracted cubic-spline NCC.
# Fast separable B-spline evaluation lets us refine many separated basins.
_S = 52
_N = 24
_R = 9
_RMAX = 8.8
_R2 = _RMAX * _RMAX

_RB = np.arange(_S, _S + _N, dtype=float)[:, None]   # row coords (24,1)
_CB = np.arange(_S, _S + _N, dtype=float)[None, :]   # col coords (1,24)

_A24 = None
_ACF = None
_SA = None
_BS = None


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


def _bspline_w(t):
    t2 = t * t
    t3 = t2 * t
    return ((1.0 - t) ** 3 / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0)


def _sample_batch(bs, shifts):
    """Sample bs at (row+shift_v, col+shift_u) over the central 24x24."""
    u = shifts[:, 0]
    v = shifts[:, 1]
    M = len(shifts)
    out = np.empty((M, _N * _N), dtype=float)
    blk = 64
    for b0 in range(0, M, blk):
        b1 = min(M, b0 + blk)
        uu = u[b0:b1, None, None]
        vv = v[b0:b1, None, None]
        yy = _RB[None, :, :] + vv          # (m,24,1)
        xx = _CB[None, :, :] + uu          # (m,1,24)
        iy = np.floor(yy).astype(np.intp)
        ix = np.floor(xx).astype(np.intp)
        ty = yy - iy
        tx = xx - ix
        w0y, w1y, w2y, w3y = _bspline_w(ty)
        w0x, w1x, w2x, w3x = _bspline_w(tx)
        wy = (w0y, w1y, w2y, w3y)
        wx = (w0x, w1x, w2x, w3x)
        acc = np.zeros((b1 - b0, _N, _N), dtype=float)
        for ky in range(4):
            rr = iy + (ky - 1)
            rr = np.clip(rr, 0, 127)
            s = np.zeros((b1 - b0, _N, _N), dtype=float)
            for kx in range(4):
                cc = ix + (kx - 1)
                cc = np.clip(cc, 0, 127)
                s += wx[kx] * bs[rr, cc]
            acc += wy[ky] * s
        out[b0:b1] = acc.reshape(b1 - b0, -1)
    return out


def _exact(shifts):
    global _A24, _ACF, _SA, _BS
    shifts = np.asarray(shifts, dtype=float)
    if shifts.ndim == 1:
        shifts = shifts[None, :]
    M = len(shifts)
    if M == 0:
        return np.zeros(0, dtype=float)
    bp = _sample_batch(_BS, shifts)
    bp -= bp.mean(axis=1, keepdims=True)
    num = bp @ _ACF
    sb = np.einsum('ij,ij->i', bp, bp)
    val = num / np.sqrt(_SA * sb + 1e-12)
    bad = (shifts[:, 0] * shifts[:, 0] + shifts[:, 1] * shifts[:, 1]) > (_R2 + 1e-9)
    val[bad] = -2.0
    return np.nan_to_num(val, nan=-2.0, posinf=-2.0, neginf=-2.0)


def _clip_disk(cand):
    cand = np.asarray(cand, dtype=float)
    if cand.ndim == 1:
        cand = cand[None, :]
    rr = np.hypot(cand[:, 0], cand[:, 1])
    over = rr > _RMAX
    if np.any(over):
        cand[over] *= (_RMAX / rr[over])[:, None]
    return cand


def _refine(cur, step, first=False):
    K = len(cur)
    if first:
        base = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) * step
    else:
        base = np.array([-1.0, 0.0, 1.0]) * step
    oy, ox = np.meshgrid(base, base, indexing='ij')
    delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
    sh = cur[:, None, :] + delta[None, :, :]
    flat = sh.reshape(-1, 2)
    val = _exact(flat).reshape(K, -1)
    take = np.argmax(val, axis=1)
    new = sh[np.arange(K), take]
    sc = val[np.arange(K), take]
    return new, sc


def estimate(A, B, G):
    global _A24, _ACF, _SA, _BS
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    a = A - G
    b = B - G

    # Cubic B-spline coefficients of the background-subtracted second frame.
    _BS = nd.spline_filter(b, order=3, mode='nearest')

    a24 = a[_S:_S + _N, _S:_S + _N]
    ac = a24 - a24.mean()
    _A24 = a24
    _ACF = ac.ravel()
    _SA = float(np.dot(_ACF, _ACF)) + 1e-12

    # Exact integer multi-aperture correlation tables.
    t24 = _table(a, b, 24)
    t32 = _table(a, b, 32)
    t44 = _table(a, b, 44)
    wide = t24 + 0.25 * t32 + 0.10 * t44

    raw = []
    raw.extend(_peaks(t24, 12))
    raw.extend(_peaks(wide, 8))
    raw.extend(_peaks(t44, 4))

    # Full-window coherent peak.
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

    cand = _clip_disk(raw)
    sc0 = _exact(cand)
    order = np.argsort(-sc0)

    # Keep diverse basins; refine all of them without pruning.
    seeds = []
    for q in order:
        u, v = float(cand[q, 0]), float(cand[q, 1])
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.30 ** 2 for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 10:
            break
    if not seeds:
        seeds = [(0.0, 0.0)]
    cur = np.asarray(seeds, dtype=float)

    # First pass covers +-0.8 px from every seed, then unpruned continuation.
    cur, sc = _refine(cur, 0.40, first=True)
    for step in (0.15, 0.055, 0.020, 0.007, 0.0025):
        cur, sc = _refine(cur, step, first=False)

    best = cur[int(np.argmax(sc))].copy()

    # Tight final polish of the global winner.
    base = (np.arange(5, dtype=float) - 2.0) * 0.0008
    oy, ox = np.meshgrid(base, base, indexing='ij')
    polish = np.stack([ox.ravel(), oy.ravel()], axis=1)
    sh = best[None, :] + polish
    sh = _clip_disk(sh)
    val = _exact(sh)
    best = sh[int(np.argmax(val))]

    base = (np.arange(3, dtype=float) - 1.0) * 0.00025
    oy, ox = np.meshgrid(base, base, indexing='ij')
    polish = np.stack([ox.ravel(), oy.ravel()], axis=1)
    sh = best[None, :] + polish
    sh = _clip_disk(sh)
    val = _exact(sh)
    best = sh[int(np.argmax(val))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RMAX:
        best *= _RMAX / r
    return float(best[0]), float(best[1])
