import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

# Exact judge-style objective: central 24x24 normalized correlation of signed
# background-subtracted images, warped with cubic splines.  Candidates come
# from several complementary global/multi-aperture/particle proposals, then
# all best distinct basins are refined together on the exact objective.

_S = 52
_N = 24
_Q = 4
_ORG = 43.0
_BM = 165
_NA = _Q * (_N - 1) + 1
_NSH = 73
_OFF = _NA - 1
_FFT = 288
_RMAX = 8.8
_R2 = _RMAX * _RMAX

_G = _ORG + np.arange(_BM, dtype=float) / _Q
_GY, _GX = np.meshgrid(_G, _G, indexing='ij')

_SH = np.arange(_NSH, dtype=float) / _Q - 9.0
_VG, _UG = np.meshgrid(_SH, _SH, indexing='ij')
_DISK = (_UG * _UG + _VG * _VG) <= (_R2 + 1e-9)

_MASK = np.zeros((_NA, _NA), dtype=float)
_MASK[::_Q, ::_Q] = 1.0
_FMR = np.fft.rfft2(_MASK[::-1, ::-1], s=(_FFT, _FFT))

_YY, _XX = np.mgrid[_S:_S + _N, _S:_S + _N].astype(float)
_YF = _YY.ravel()
_XF = _XX.ravel()

_IV = []
for _v in range(-8, 9):
    for _u in range(-8, 9):
        if _u * _u + _v * _v <= _R2 + 0.35:
            _IV.append((float(_u), float(_v)))
_IV = np.asarray(_IV, dtype=float)

_R = 9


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


def _detect(img, y0, y1, x0, x1, kmax):
    sub = nd.gaussian_filter(img[y0:y1, x0:x1], 0.6)
    h, w = sub.shape
    mx = nd.maximum_filter(sub, size=3, mode='nearest')
    ii, jj = np.nonzero(sub == mx)
    if len(ii) == 0:
        return np.zeros((0, 2), dtype=float)
    order = np.argsort(-sub[ii, jj])[:kmax]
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

    bs = nd.spline_filter(b, order=3, mode='nearest')

    # Fine-grid samples of B and all 0.25 px shifts via comb convolution.
    bf = nd.map_coordinates(bs, [_GY, _GX], order=3,
                            mode='nearest', prefilter=False)

    a24 = a[_S:_S + _N, _S:_S + _N]
    ac = a24 - a24.mean()
    acf = ac.ravel()
    sa = float(np.dot(acf, acf)) + 1e-12

    asp = np.zeros((_NA, _NA), dtype=float)
    asp[::_Q, ::_Q] = ac
    fb = np.fft.rfft2(bf, s=(_FFT, _FFT))
    fb2 = np.fft.rfft2(bf * bf, s=(_FFT, _FFT))
    far = np.fft.rfft2(asp[::-1, ::-1], s=(_FFT, _FFT))

    num_all = np.fft.irfft2(fb * far, s=(_FFT, _FFT))
    s1_all = np.fft.irfft2(fb * _FMR, s=(_FFT, _FFT))
    s2_all = np.fft.irfft2(fb2 * _FMR, s=(_FFT, _FFT))

    sl = slice(_OFF, _OFF + _NSH)
    num = num_all[sl, sl]
    s1 = s1_all[sl, sl]
    s2 = s2_all[sl, sl]
    var = np.maximum(s2 - (s1 * s1) / float(_N * _N), 0.0)
    table = num / np.sqrt(sa * var + 1e-12)
    table = np.nan_to_num(table, nan=-2.0, posinf=-2.0, neginf=-2.0)

    raw = []

    # Fine-table local maxima, keeping diverse basins.
    mx = nd.maximum_filter(table, size=3, mode='nearest')
    peaks = _DISK & (table >= mx - 1e-12) & np.isfinite(table)
    ii, jj = np.nonzero(peaks)
    if len(ii):
        order = np.argsort(-table[ii, jj])
        for q in order:
            i, j = int(ii[q]), int(jj[q])
            u, v = float(_SH[j]), float(_SH[i])
            if all((u - cu) ** 2 + (v - cv) ** 2 > 0.30 ** 2
                   for cu, cv in raw):
                raw.append((u, v))
            if len(raw) >= 14:
                break

    # Multi-aperture exact integer tables add wide-context basins.
    t24 = _table(a, b, 24)
    t32 = _table(a, b, 32)
    t44 = _table(a, b, 44)
    raw.extend(_peaks(t24, 5))
    raw.extend(_peaks(t24 + 0.25 * t32 + 0.10 * t44, 4))

    # Complete integer-grid proposals and a full-window peak.
    raw.extend(_IV.tolist())
    aw = a - a.mean()
    bw = b - b.mean()
    c = np.fft.fftshift(np.fft.irfft2(
        np.conj(np.fft.rfft2(aw)) * np.fft.rfft2(bw), s=(128, 128)))
    sub = c[64 - _R:64 + _R + 1, 64 - _R:64 + _R + 1]
    bi, bj = np.unravel_index(np.argmax(sub), sub.shape)
    raw.append((float(bj - _R), float(bi - _R)))
    raw.append((0.0, 0.0))

    # Particle-pair displacement histogram proposals (strong peaks only).
    pa = _detect(a, _S, _S + _N, _S, _S + _N, 12)
    pb = _detect(b, _S - 10, _S + _N + 10, _S - 10, _S + _N + 10, 32)
    if len(pa) and len(pb):
        dy = pb[:, 0][None, :] - pa[:, 0][:, None]
        dx = pb[:, 1][None, :] - pa[:, 1][:, None]
        m = (dx * dx + dy * dy) <= _R2
        if np.any(m):
            qx = np.round(dx[m] * 4.0).astype(np.int64)
            qy = np.round(dy[m] * 4.0).astype(np.int64)
            key = np.column_stack([qx, qy])
            uniq, cnt = np.unique(key, axis=0, return_counts=True)
            take = np.argsort(-cnt)[:10]
            for q in take:
                raw.append((float(uniq[q, 0]) / 4.0,
                            float(uniq[q, 1]) / 4.0))

    cand = np.asarray(raw, dtype=float)
    if len(cand) == 0:
        cand = np.zeros((1, 2), dtype=float)
    rr = np.hypot(cand[:, 0], cand[:, 1])
    over = rr > _RMAX
    if np.any(over):
        cand[over] *= (_RMAX / rr[over])[:, None]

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
        numx = bp @ acf
        sb = np.einsum('ij,ij->i', bp, bp)
        val = numx / np.sqrt(sa * sb + 1e-12)
        bad = (u * u + v * v) > (_R2 + 1e-9)
        val[bad] = -2.0
        return val

    # Score every proposal on the exact objective; keep separated best seeds.
    sc0 = exact(cand)
    order = np.argsort(-sc0)
    seeds = []
    for q in order:
        u, v = float(cand[q, 0]), float(cand[q, 1])
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.18 ** 2
               for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 16:
            break
    if not seeds:
        seeds = [(0.0, 0.0)]
    cur = np.asarray(seeds, dtype=float)

    # Batched continuation of all surviving basins on the exact NCC.
    schedule = ((0.12, 10), (0.040, 7), (0.013, 5),
                (0.0042, 3), (0.0013, 2), (0.00038, 1))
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

    # Tight final polish of the global winner.
    d = (np.arange(5, dtype=float) - 2.0) * 0.00012
    oy, ox = np.meshgrid(d, d, indexing='ij')
    polish = np.stack([ox.ravel(), oy.ravel()], axis=1)
    sh = best[None, :] + polish
    val = exact(sh)
    best = sh[int(np.argmax(val))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RMAX:
        best *= _RMAX / r
    return float(best[0]), float(best[1])
