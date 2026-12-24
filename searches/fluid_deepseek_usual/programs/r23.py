import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

_S = 52
_N = 24
_R = 9
_RMAX = 8.8
_R2MAX = _RMAX * _RMAX
_NPIX = _N * _N

# Fast separable cubic B-spline sampling coordinates over the central 24x24.
_RB = np.arange(_S, _S + _N, dtype=float)[:, None]
_CB = np.arange(_S, _S + _N, dtype=float)[None, :]

# Quarter-pixel global correlation geometry.
_ORG = 43.0
_BM = 165
_NA = 4 * (_N - 1) + 1          # 93
_NSH = 73
_OFF = _NA - 1                  # 92
_FFT = 288
_GRID = _ORG + np.arange(_BM, dtype=float) / 4.0
_GY, _GX = np.meshgrid(_GRID, _GRID, indexing='ij')
_SH = np.arange(_NSH, dtype=float) / 4.0 - 9.0
_VG, _UG = np.meshgrid(_SH, _SH, indexing='ij')
_DISK = (_UG * _UG + _VG * _VG) <= (_R2MAX + 1e-9)

_MASK = np.zeros((_NA, _NA), dtype=float)
_MASK[::4, ::4] = 1.0
_FMR = np.fft.rfft2(_MASK[::-1, ::-1], s=(_FFT, _FFT))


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


def _bspline_w(t):
    t2 = t * t
    t3 = t2 * t
    return ((1.0 - t) ** 3 / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0)


def _sample_batch(bs, shifts):
    shifts = np.asarray(shifts, dtype=float)
    M = len(shifts)
    out = np.empty((M, _NPIX), dtype=float)
    if M == 0:
        return out
    u = shifts[:, 0]
    v = shifts[:, 1]
    blk = 64
    for b0 in range(0, M, blk):
        b1 = min(M, b0 + blk)
        uu = u[b0:b1, None, None]
        vv = v[b0:b1, None, None]
        yy = _RB[None, :, :] + vv
        xx = _CB[None, :, :] + uu
        iy = np.floor(yy).astype(np.intp)
        ix = np.floor(xx).astype(np.intp)
        wy = _bspline_w(yy - iy)
        wx = _bspline_w(xx - ix)
        acc = np.zeros((b1 - b0, _N, _N), dtype=float)
        for ky in range(4):
            rr = np.clip(iy + (ky - 1), 0, 127)
            s = np.zeros((b1 - b0, _N, _N), dtype=float)
            for kx in range(4):
                cc = np.clip(ix + (kx - 1), 0, 127)
                s += wx[kx] * bs[rr, cc]
            acc += wy[ky] * s
        out[b0:b1] = acc.reshape(b1 - b0, -1)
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
        bp = _sample_batch(bs, shifts)
        bp -= bp.mean(axis=1, keepdims=True)
        num = bp @ acf
        sb = np.einsum('ij,ij->i', bp, bp)
        val = num / np.sqrt(sa * sb + 1e-12)
        bad = (shifts[:, 0] ** 2 + shifts[:, 1] ** 2) > (_R2MAX + 1e-9)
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

    # Exact cubic-spline NCC on a global quarter-pixel comb grid.
    bf = nd.map_coordinates(bs, [_GY, _GX], order=3, mode='nearest',
                            prefilter=False)
    asp = np.zeros((_NA, _NA), dtype=float)
    asp[::4, ::4] = ac

    fb = np.fft.rfft2(bf, s=(_FFT, _FFT))
    fb2 = np.fft.rfft2(bf * bf, s=(_FFT, _FFT))
    far = np.fft.rfft2(asp[::-1, ::-1], s=(_FFT, _FFT))

    num_all = np.fft.irfft2(fb * far, s=(_FFT, _FFT))
    s1_all = np.fft.irfft2(fb * _FMR, s=(_FFT, _FFT))
    s2_all = np.fft.irfft2(fb2 * _FMR, s=(_FFT, _FFT))

    sl = slice(_OFF, _OFF + _NSH)
    num_t = num_all[sl, sl]
    s1_t = s1_all[sl, sl]
    s2_t = s2_all[sl, sl]
    var = np.maximum(s2_t - (s1_t * s1_t) / float(_NPIX), 0.0)
    tab = num_t / np.sqrt(sa * var + 1e-12)
    tab = np.nan_to_num(tab, nan=-2.0, posinf=-2.0, neginf=-2.0)
    tab = np.where(_DISK, tab, -2.0)

    mx = nd.maximum_filter(tab, size=3, mode='nearest')
    ii, jj = np.nonzero(_DISK & (tab >= mx - 1e-12))
    if len(ii):
        order = np.argsort(-tab[ii, jj])
        grid_raw = [(float(_SH[jj[q]]), float(_SH[ii[q]]))
                    for q in order[:40]]
    else:
        i, j = np.unravel_index(int(np.argmax(tab)), tab.shape)
        grid_raw = [(float(_SH[j]), float(_SH[i]))]

    seeds = []
    for u, v in grid_raw:
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.32 ** 2
               for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 8:
            break

    # Canonical wide-context hypotheses guard narrow sub-grid peaks.
    t24 = _table(a, b, 24)
    t32 = _table(a, b, 32)
    t44 = _table(a, b, 44)
    comb = t24 + 0.25 * t32 + 0.10 * t44
    wide_raw = []
    wide_raw.extend(_peaks(t24, 5))
    wide_raw.extend(_peaks(comb, 3))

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

    wp = clip_disk(wide_raw)
    wv = exact(wp)
    for q in np.argsort(-wv):
        u, v = float(wp[q, 0]), float(wp[q, 1])
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.38 ** 2
               for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 12:
            break

    if not seeds:
        seeds = [(0.0, 0.0)]
    cur = np.asarray(seeds, dtype=float)

    # Unpruned continuation of every basin on the exact central-24 NCC.
    for step in (0.30, 0.10, 0.033, 0.011, 0.0037, 0.0012):
        K = len(cur)
        d = np.array([-step, 0.0, step])
        oy, ox = np.meshgrid(d, d, indexing='ij')
        delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
        sh = cur[:, None, :] + delta[None, :, :]
        val = exact(sh.reshape(-1, 2)).reshape(K, -1)
        take = np.argmax(val, axis=1)
        cur = sh[np.arange(K), take]

    sc = exact(cur)
    best = cur[int(np.argmax(sc))].copy()

    # Tight final polishing of the global winner.
    for width, step in ((5, 0.00030), (3, 0.00010)):
        d = (np.arange(width, dtype=float) - (width - 1) / 2.0) * step
        oy, ox = np.meshgrid(d, d, indexing='ij')
        delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
        sh = best[None, :] + delta
        val = exact(sh)
        best = sh[int(np.argmax(val))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RMAX:
        best *= _RMAX / r
    return float(best[0]), float(best[1])
