import numpy as np
from scipy import ndimage as nd

_S = 52
_N = 24
_NPIX = _N * _N
_RMAX = 8.8
_R2MAX = _RMAX * _RMAX

_YY, _XX = np.mgrid[_S:_S + _N, _S:_S + _N].astype(float)
_YF = _YY.ravel()
_XF = _XX.ravel()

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


def _bilinear_grid(I, GY, GX):
    iy = np.floor(GY).astype(np.intp)
    ix = np.floor(GX).astype(np.intp)
    fy = GY - iy
    fx = GX - ix
    return ((I[iy, ix] * (1.0 - fy) + I[iy + 1, ix] * fy) * (1.0 - fx)
            + (I[iy, ix + 1] * (1.0 - fy) + I[iy + 1, ix + 1] * fy) * fx)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    a = A - G
    b = B - G

    a24 = a[_S:_S + _N, _S:_S + _N]
    ac = a24 - a24.mean()
    acf = ac.ravel()
    sa = float(np.dot(acf, acf)) + 1e-12

    def ncc_lin(shifts):
        shifts = np.asarray(shifts, dtype=float)
        if shifts.ndim == 1:
            shifts = shifts[None, :]
        M = len(shifts)
        if M == 0:
            return np.zeros(0, dtype=float)
        out = np.empty(M, dtype=float)
        for q0 in range(0, M, 96):
            q1 = min(M, q0 + 96)
            u = shifts[q0:q1, 0]
            v = shifts[q0:q1, 1]
            yy = _YF[None, :] + v[:, None]
            xx = _XF[None, :] + u[:, None]
            iy = np.floor(yy).astype(np.intp)
            ix = np.floor(xx).astype(np.intp)
            fy = yy - iy
            fx = xx - ix
            bp = ((b[iy, ix] * (1.0 - fy) + b[iy + 1, ix] * fy) * (1.0 - fx)
                  + (b[iy, ix + 1] * (1.0 - fy) + b[iy + 1, ix + 1] * fy) * fx)
            bp -= bp.mean(axis=1, keepdims=True)
            num = bp @ acf
            sb = np.einsum('ij,ij->i', bp, bp)
            val = num / np.sqrt(sa * sb + 1e-12)
            bad = (u * u + v * v) > (_R2MAX + 1e-9)
            val[bad] = -2.0
            out[q0:q1] = np.nan_to_num(val, nan=-2.0, posinf=-2.0, neginf=-2.0)
        return out

    # Exact bilinear NCC on a global quarter-pixel comb grid.
    bf = _bilinear_grid(b, _GY, _GX)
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
    table = num_t / np.sqrt(sa * var + 1e-12)
    table = np.nan_to_num(table, nan=-2.0, posinf=-2.0, neginf=-2.0)
    table = np.where(_DISK, table, -2.0)

    # All prominent local maxima on the global grid.
    mx = nd.maximum_filter(table, size=3, mode='nearest')
    ii, jj = np.nonzero(_DISK & (table >= mx - 1e-12))
    if len(ii):
        order = np.argsort(-table[ii, jj])
        raw = [(float(_SH[j]), float(_SH[i])) for i, j in
               zip(ii[order[:24]], jj[order[:24]])]
    else:
        i, j = np.unravel_index(int(np.argmax(table)), table.shape)
        raw = [(float(_SH[j]), float(_SH[i]))]

    cand = np.asarray(raw, dtype=float)
    sc0 = ncc_lin(cand)
    seeds = []
    for q in np.argsort(-sc0):
        u, v = float(cand[q, 0]), float(cand[q, 1])
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.30 ** 2 for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 12:
            break
    if not seeds:
        seeds = [(0.0, 0.0)]
    cur = np.asarray(seeds, dtype=float)

    # Unpruned coarse-to-fine continuation of every basin on the exact
    # bilinear central-24 NCC.
    for step in (0.20, 0.07, 0.025, 0.009, 0.003, 0.001, 0.0003):
        K = len(cur)
        d = np.array([-step, 0.0, step])
        oy, ox = np.meshgrid(d, d, indexing='ij')
        delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
        sh = cur[:, None, :] + delta[None, :, :]
        val = ncc_lin(sh.reshape(-1, 2)).reshape(K, -1)
        take = np.argmax(val, axis=1)
        cur = sh[np.arange(K), take]

    sc = ncc_lin(cur)
    best = cur[int(np.argmax(sc))].copy()

    for width, step in ((5, 0.00025), (3, 0.00008)):
        d = (np.arange(width, dtype=float) - (width - 1) / 2.0) * step
        oy, ox = np.meshgrid(d, d, indexing='ij')
        delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
        sh = best[None, :] + delta
        val = ncc_lin(sh)
        best = sh[int(np.argmax(val))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RMAX:
        best *= _RMAX / r
    return float(best[0]), float(best[1])
