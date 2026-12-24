import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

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
    ii, jj = np.nonzero(t >= mx - 1e-12)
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
        M = len(shifts)
        if M == 0:
            return np.zeros(0, dtype=float)
        u = shifts[:, 0]
        v = shifts[:, 1]
        yy = (_YF[None, :] + v[:, None]).ravel()
        xx = (_XF[None, :] + u[:, None]).ravel()
        bp = nd.map_coordinates(bs, [yy, xx], order=3,
                                mode='nearest', prefilter=False)
        bp = bp.reshape(M, _N * _N)
        bp -= bp.mean(axis=1, keepdims=True)
        num = bp @ acf
        sb = np.einsum('ij,ij->i', bp, bp)
        val = num / np.sqrt(sa * sb + 1e-12)
        bad = (u * u + v * v) > (_R2 + 1e-9)
        val[bad] = -2.0
        return np.nan_to_num(val, nan=-2.0, posinf=-2.0, neginf=-2.0)

    def clip_disk(pts):
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 1:
            pts = pts[None, :]
        rr = np.hypot(pts[:, 0], pts[:, 1])
        over = rr > _RMAX
        if np.any(over):
            pts[over] *= (_RMAX / rr[over])[:, None]
        return pts

    # Global exact 0.5-pixel evaluation over the physical displacement disk.
    axis = np.arange(-9.0, 9.01, 0.5)
    Gu, Gv = np.meshgrid(axis, axis, indexing='xy')
    disk = (Gu * Gu + Gv * Gv) <= (_R2 + 1e-9)
    grid_pts = np.stack([Gu[disk], Gv[disk]], axis=1)
    grid_val = ncc(grid_pts)
    score = np.full(Gu.shape, -2.0, dtype=float)
    score[disk] = grid_val

    mx = nd.maximum_filter(score, size=3, mode='nearest')
    li, lj = np.nonzero(disk & (score >= mx - 1e-12))
    if len(li):
        order = np.argsort(-score[li, lj])
        dense_raw = [(float(Gu[li[q], lj[q]]),
                      float(Gv[li[q], lj[q]])) for q in order[:40]]
    else:
        q = int(np.argmax(score))
        i, j = np.unravel_index(q, score.shape)
        dense_raw = [(float(Gu[i, j]), float(Gv[i, j]))]

    seeds = []
    for u, v in dense_raw:
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.45 ** 2
               for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 9:
            break

    # Separated wide-context hypotheses, kept even if the noisy centre
    # alone scores them below dense-grid noise maxima.
    t24 = _table(a, b, 24)
    t32 = _table(a, b, 32)
    t44 = _table(a, b, 44)
    comb = t24 + 0.25 * t32 + 0.10 * t44

    wide_raw = []
    wide_raw.extend(_peaks(t24, 6))
    wide_raw.extend(_peaks(comb, 4))
    wide_raw.extend(_peaks(t44, 3))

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
    wide_raw.append((float(bj - _R + fu), float(bi - _R + fv)))
    wide_raw.append((0.0, 0.0))

    wide_pts = clip_disk(wide_raw)
    wide_val = ncc(wide_pts)
    for q in np.argsort(-wide_val):
        u, v = float(wide_pts[q, 0]), float(wide_pts[q, 1])
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.45 ** 2
               for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 14:
            break

    cur = np.asarray(seeds if seeds else [(0.0, 0.0)], dtype=float)

    # Unpruned coarse-to-fine continuation on the exact central-24 NCC.
    for step in (0.25, 0.08, 0.027, 0.009, 0.003, 0.001):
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

    # Tight final polishing of the global winner.
    for width, step in ((5, 0.00025), (3, 0.00008)):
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
