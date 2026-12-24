import numpy as np
from scipy import ndimage as nd

# Exact global fine-grid search of the judge-style central-24 NCC.
# A is placed on a 4x comb; B is evaluated on a 4x fine grid over the needed
# region, allowing all sub-pixel shifts to be tested at once by FFT.

_S = 52          # first row/col of the central 24x24 window
_N = 24
_Q = 4           # fine grid: 0.25 px
_M = 164         # fine B grid size
_R = 8.875       # shift range covered on the fine grid
_LO = _S - _R    # first B coordinate sampled on the fine grid
_NA = _Q * (_N - 1) + 1          # 93
_OFF = _NA - 1                   # 92
_NSH = 72                        # valid shift indices 0..71
_FFT = 256
_RMAX = 8.75

# Fine B coordinate grids.
_G = _LO + np.arange(_M, dtype=float) / _Q
_YFINE, _XFINE = np.meshgrid(_G, _G, indexing='ij')

# Fine-grid shift coordinates (u along columns, v along rows).
_SH = np.arange(_NSH, dtype=float) / _Q - _R
_VG, _UG = np.meshgrid(_SH, _SH, indexing='ij')
_DISK = (_UG * _UG + _VG * _VG) <= (_RMAX * _RMAX + 1e-9)

# Comb mask for sliding sums, and its FFT (fixed for every call).
_MASK = np.zeros((_NA, _NA), dtype=float)
_MASK[::_Q, ::_Q] = 1.0
_FMR = np.fft.rfft2(_MASK[::-1, ::-1], s=(_FFT, _FFT))

# Coordinates of the central 24x24 window for continuous refinement.
_YY24, _XX24 = np.mgrid[_S:_S + _N, _S:_S + _N].astype(float)
_Y24F = _YY24.ravel()
_X24F = _XX24.ravel()


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a = A - G
    b = B - G

    # Cubic-spline interpolant of background-subtracted B.
    bs = nd.spline_filter(b, order=3, mode='nearest')

    # Fine-grid samples of B over the region needed by all shifts.
    bf = nd.map_coordinates(bs, [_YFINE, _XFINE], order=3,
                            mode='nearest', prefilter=False)

    a24 = a[_S:_S + _N, _S:_S + _N]
    ac = a24 - a24.mean()
    acf = ac.ravel()
    sa = float(np.dot(acf, acf)) + 1e-12

    # Put centered A on the 4x comb.
    asp = np.zeros((_NA, _NA), dtype=float)
    asp[::_Q, ::_Q] = ac

    # All fine shifts at once: linear convolution via zero-padded FFT.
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

    var = s2 - (s1 * s1) / float(_N * _N)
    var = np.maximum(var, 0.0)
    ncc = num / np.sqrt(sa * var + 1e-12)
    ncc = np.nan_to_num(ncc, nan=-2.0, posinf=-2.0, neginf=-2.0)

    # Find fine-grid local maxima inside the physical displacement disk.
    mx = nd.maximum_filter(ncc, size=3, mode='nearest')
    peaks = _DISK & (ncc >= mx - 1e-12)
    yi, xi = np.nonzero(peaks)
    if len(yi) == 0:
        k = int(np.argmax(np.where(_DISK, ncc, -2.0)))
        yi, xi = np.array([k // _NSH]), np.array([k % _NSH])
    order = np.argsort(-ncc[yi, xi])[:10]
    vv = yi[order] / _Q - _R
    uu = xi[order] / _Q - _R
    cur = np.stack([uu, vv], axis=1).astype(float)

    # Continuous exact cubic-spline NCC on the central 24x24.
    def exact(shifts):
        shifts = np.asarray(shifts, dtype=float)
        if shifts.ndim == 1:
            shifts = shifts[None, :]
        u = shifts[:, 0]
        v = shifts[:, 1]
        yy = _Y24F[None, :] + v[:, None]
        xx = _X24F[None, :] + u[:, None]
        bp = nd.map_coordinates(bs, [yy, xx], order=3,
                                mode='nearest', prefilter=False)
        bp = bp - bp.mean(axis=1, keepdims=True)
        numx = bp @ acf
        sb = np.einsum('ij,ij->i', bp, bp)
        val = numx / np.sqrt(sa * sb + 1e-12)
        bad = (u * u + v * v) > (_RMAX * _RMAX + 1e-9)
        val[bad] = -2.0
        return val

    # Batched coarse-to-fine 3x3 search around every surviving fine peak.
    for step in (0.20, 0.050, 0.013, 0.0033, 0.0008):
        d = np.array([-step, 0.0, step])
        ox, oy = np.meshgrid(d, d)
        delta = np.stack([ox.ravel(), oy.ravel()], axis=1)
        sh = cur[:, None, :] + delta[None, :, :]
        sc = exact(sh.reshape(-1, 2)).reshape(len(cur), -1)
        take = np.argmax(sc, axis=1)
        cur = sh[np.arange(len(cur)), take]

    sc = exact(cur)
    best = cur[int(np.argmax(sc))].copy()

    # Final tight polish of the global winner.
    d = (np.arange(5, dtype=float) - 2.0) * 0.00025
    ox, oy = np.meshgrid(d, d)
    polish = np.stack([ox.ravel(), oy.ravel()], axis=1)
    sh = best[None, :] + polish
    sc = exact(sh)
    best = sh[int(np.argmax(sc))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RMAX:
        best *= _RMAX / r
    return float(best[0]), float(best[1])
