import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

_S = 52
_N = 24
_R = 9
_RMAX = 8.8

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

    def ncc(shifts):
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
        bad = (u * u + v * v) > (_RMAX * _RMAX + 1e-9)
        val[bad] = -2.0
        return np.nan_to_num(val, nan=-2.0, posinf=-2.0, neginf=-2.0)

    def clip_disk(cand):
        cand = np.asarray(cand, dtype=float)
        if cand.ndim == 1:
            cand = cand[None, :]
        rr = np.hypot(cand[:, 0], cand[:, 1])
        over = rr > _RMAX
        if np.any(over):
            cand[over] *= (_RMAX / rr[over])[:, None]
        return cand

    t24 = _table(a, b, 24)
    t32 = _table(a, b, 32)
    t44 = _table(a, b, 44)
    comb = t24 + 0.25 * t32 + 0.10 * t44

    # r09's canonical proposal set: separated wide-context hypotheses.
    base = []
    base.extend(_peaks(t24, 5))
    base.extend(_peaks(comb, 3))

    aw = a - a.mean()
    bw = b - b.mean()
    c = np.fft.fftshift(np.fft.irfft2(
        np.conj(np.fft.rfft2(aw)) * np.fft.rfft2(bw), s=(128, 128)))
    sub = c[64 - _R:64 + _R + 1, 64 - _R:64 + _R + 1]
    bi, bj = np.unravel_index(np.argmax(sub), sub.shape)
    base.append((float(bj - _R), float(bi - _R)))
    base.append((0.0, 0.0))

    cb = clip_disk(base)
    scb = ncc(cb)
    order = np.argsort(-scb)
    seeds = []
    for q in order:
        u, v = float(cb[q, 0]), float(cb[q, 1])
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.42 ** 2 for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 8:
            break

    # Preserve all eight canonical seeds; append at most two extra separated
    # multi-aperture basins (helps sparse/narrow peaks without crowding).
    extra_raw = []
    extra_raw.extend(_peaks(t24, 12)[5:])
    extra_raw.extend(_peaks(comb, 8)[3:])
    extra_raw.extend(_peaks(t44, 4))
    if extra_raw:
        ce = clip_disk(extra_raw)
        sce = ncc(ce)
        for q in np.argsort(-sce):
            u, v = float(ce[q, 0]), float(ce[q, 1])
            if all((u - su) ** 2 + (v - sv) ** 2 > 0.42 ** 2 for su, sv in seeds):
                seeds.append((u, v))
            if len(seeds) >= 10:
                break

    cur = np.asarray(seeds if seeds else [(0.0, 0.0)], dtype=float)

    # r09's unpruned exact-NCC coarse-to-fine continuation.
    for step in (0.48, 0.15, 0.047, 0.015, 0.0048):
        K = len(cur)
        d = np.array([-step, 0.0, step])
        oy, ox = np.meshgrid(d, d, indexing='ij')
        delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
        sh = cur[:, None, :] + delta[None, :, :]
        val = ncc(sh.reshape(-1, 2)).reshape(K, -1)
        take = np.argmax(val, axis=1)
        cur = sh[np.arange(K), take]

    sc = ncc(cur)
    best = cur[int(np.argmax(sc))].copy()

    # Final 5x5 polish plus one fine 3x3 polish.
    for width, step in ((5, 0.0012), (3, 0.0004)):
        d = (np.arange(width, dtype=float) - (width - 1) / 2.0) * step
        oy, ox = np.meshgrid(d, d, indexing='ij')
        delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
        sh = best[None, :] + delta
        val = ncc(sh)
        best = sh[int(np.argmax(val))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RMAX:
        best *= _RMAX / r
    return float(best[0]), float(best[1])
