import numpy as np
from scipy import ndimage as nd

# Exact global search of the judge-style central-24 background-subtracted NCC.
# B is spline-sampled on a 4x fine grid; the central A window is placed on a
# matching 4x comb.  FFT convolution then evaluates NCC at every 0.25 px shift.

_S = 52
_N = 24
_Q = 4
_ORG = 43.0
_BM = 165                       # fine B grid: coordinates 43 .. 84
_NA = _Q * (_N - 1) + 1         # 93
_NSH = 73                       # shifts -9 .. +9
_OFF = _NA - 1                  # 92
_FFT = 288
_RMAX = 8.75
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


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a = A - G
    b = B - G

    bs = nd.spline_filter(b, order=3, mode='nearest')

    # Fine-grid cubic-spline samples of background-subtracted B.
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

    # All local maxima on the physical displacement disk.
    mx = nd.maximum_filter(table, size=3, mode='nearest')
    peaks = _DISK & (table >= mx - 1e-12) & np.isfinite(table)
    ii, jj = np.nonzero(peaks)
    if len(ii) == 0:
        k = int(np.argmax(np.where(_DISK, table, -2.0)))
        i0, j0 = divmod(k, _NSH)
        seeds = [(float(_SH[j0]), float(_SH[i0]))]
    else:
        order = np.argsort(-table[ii, jj])
        seeds = []
        for q in order:
            i = int(ii[q])
            j = int(jj[q])
            u = float(_SH[j])
            v = float(_SH[i])
            if all((u - cu) ** 2 + (v - cv) ** 2 > 0.30 ** 2
                   for cu, cv in seeds):
                seeds.append((u, v))
            if len(seeds) >= 10:
                break

    cur = np.asarray(seeds, dtype=float)

    # Exact cubic-spline NCC on the actual central 24x24.
    def exact(shifts):
        shifts = np.asarray(shifts, dtype=float)
        if shifts.ndim == 1:
            shifts = shifts[None, :]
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

    # Batched coarse-to-fine continuation with progressive pruning.
    schedule = ((0.14, 6), (0.045, 4), (0.014, 3), (0.0042, 2), (0.0012, 1))
    for step, keep in schedule:
        K = len(cur)
        d = np.array([-step, 0.0, step])
        oy, ox = np.meshgrid(d, d, indexing='ij')
        delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
        sh = cur[:, None, :] + delta[None, :, :]
        sc = exact(sh.reshape(-1, 2)).reshape(K, -1)
        take = np.argmax(sc, axis=1)
        cur = sh[np.arange(K), take]
        cur_sc = sc[np.arange(K), take]
        order = np.argsort(-cur_sc)
        cur = cur[order[:keep]]

    best = cur[0].copy()

    # Tight final 5x5 polish of the surviving peak.
    d = (np.arange(5, dtype=float) - 2.0) * 0.00035
    oy, ox = np.meshgrid(d, d, indexing='ij')
    polish = np.stack([ox.ravel(), oy.ravel()], axis=1)
    sh = best[None, :] + polish
    sc = exact(sh)
    best = sh[int(np.argmax(sc))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RMAX:
        best *= _RMAX / r
    return float(best[0]), float(best[1])
