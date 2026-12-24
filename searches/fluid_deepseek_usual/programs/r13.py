import numpy as np
from scipy import ndimage as nd

# Exact central-24 background-subtracted NCC; global 0.25 px FFT-comb proposal,
# integer exact proposals, then batched cubic-spline continuation.
_S = 52
_N = 24
_Q = 4
_ORG = 43.0
_BM = 165
_NA = _Q * (_N - 1) + 1
_NSH = 73
_OFF = _NA - 1
_FFT = 288
_RMAX = 7.8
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
for _iv in range(-8, 9):
    for _iu in range(-8, 9):
        if _iu * _iu + _iv * _iv <= _R2 + 0.35:
            _IV.append((float(_iu), float(_iv)))
_IV = np.asarray(_IV, dtype=float)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    a = A - G
    b = B - G

    bs = nd.spline_filter(b, order=3, mode='nearest')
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

    mx = nd.maximum_filter(table, size=3, mode='nearest')
    peaks = _DISK & (table >= mx - 1e-12) & np.isfinite(table)
    ii, jj = np.nonzero(peaks)
    order = np.argsort(-table[ii, jj]) if len(ii) else []
    raw = []
    for q in order:
        i, j = int(ii[q]), int(jj[q])
        u, v = float(_SH[j]), float(_SH[i])
        if all((u - cu) ** 2 + (v - cv) ** 2 > 0.25 ** 2 for cu, cv in raw):
            raw.append((u, v))
        if len(raw) >= 12:
            break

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

    # Exact integer-grid samples add basins the 0.25 px table can under-sample.
    raw.extend(_IV.tolist())

    # Wide-context integer peak and zero as weak fallback proposals.
    aw = a - a.mean()
    bw = b - b.mean()
    c = np.fft.fftshift(np.fft.irfft2(
        np.conj(np.fft.rfft2(aw)) * np.fft.rfft2(bw), s=(128, 128)))
    sub = c[64 - 8:65 + 8, 64 - 8:65 + 8]
    i, j = np.unravel_index(np.argmax(sub), sub.shape)
    raw.append((float(j - 8), float(i - 8)))
    raw.append((0.0, 0.0))

    cand = np.asarray(raw, dtype=float)
    rr = np.hypot(cand[:, 0], cand[:, 1])
    over = rr > _RMAX
    if np.any(over):
        cand[over] *= (_RMAX / rr[over])[:, None]

    sc0 = exact(cand)
    order = np.argsort(-sc0)
    seeds = []
    for q in order:
        u, v = float(cand[q, 0]), float(cand[q, 1])
        if all((u - su) ** 2 + (v - sv) ** 2 > 0.20 ** 2 for su, sv in seeds):
            seeds.append((u, v))
        if len(seeds) >= 16:
            break
    if not seeds:
        seeds = [(0.0, 0.0)]
    cur = np.asarray(seeds, dtype=float)

    schedule = ((0.16, 9), (0.055, 6), (0.018, 4),
                (0.0060, 3), (0.0020, 2), (0.0007, 1))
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

    d = (np.arange(5, dtype=float) - 2.0) * 0.00028
    oy, ox = np.meshgrid(d, d, indexing='ij')
    polish = np.stack([ox.ravel(), oy.ravel()], axis=1)
    sh = best[None, :] + polish
    val = exact(sh)
    best = sh[int(np.argmax(val))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RMAX:
        best *= _RMAX / r
    return float(best[0]), float(best[1])
