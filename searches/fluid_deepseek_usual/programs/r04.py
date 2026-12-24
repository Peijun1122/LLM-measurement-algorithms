import numpy as np
from scipy import ndimage as nd

_S = 52
_R = 9
_SIZE = 24
_NREG = 42
_RMAX = 8.5

_YY, _XX = np.mgrid[_S:_S + _SIZE, _S:_S + _SIZE].astype(float)


def _box_sums(M, size):
    cs = np.zeros((M.shape[0] + 1, M.shape[1] + 1), dtype=float)
    cs[1:, 1:] = M.cumsum(0).cumsum(1)
    H = M.shape[0] - size + 1
    return (cs[size:size + H, size:size + H]
            - cs[0:H, size:size + H]
            - cs[size:size + H, 0:H]
            + cs[0:H, 0:H])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    a = A - G
    b = B - G

    a24 = a[_S:_S + _SIZE, _S:_S + _SIZE]
    ac = a24 - a24.mean()
    acf = ac.ravel()
    sa = float(np.dot(acf, acf)) + 1e-12

    lo = _S - _R
    reg = b[lo:lo + _NREG, lo:lo + _NREG]

    # Global, FFT-upsampled cross-correlation of the central 24x24 template
    # against the surrounding 42x42 region (0.25 px grid).
    N = 64
    q = 4
    M = N * q
    T = np.zeros((N, N), dtype=float)
    R = np.zeros((N, N), dtype=float)
    T[:_SIZE, :_SIZE] = ac
    R[:_NREG, :_NREG] = reg

    F = np.conj(np.fft.fft2(T)) * np.fft.fft2(R)
    Fc = np.fft.fftshift(F)
    Fp = np.zeros((M, M), dtype=complex)
    off = (M - N) // 2
    Fp[off:off + N, off:off + N] = Fc
    c_up = np.real(np.fft.ifft2(np.fft.ifftshift(Fp))) * (q * q)

    K = (2 * _R) * q + 1
    num = c_up[:K, :K]

    # Local variance of the shifted 24x24 B-window, interpolated to 0.25 px.
    s1 = _box_sums(reg, _SIZE)
    s2 = _box_sums(reg * reg, _SIZE)
    var = np.maximum(s2 - s1 * s1 / float(_SIZE * _SIZE), 0.0)

    dd = np.arange(K, dtype=float) / q
    DY, DX = np.meshgrid(dd, dd, indexing='ij')
    var_up = nd.map_coordinates(var, [DY, DX], order=1, mode='nearest')

    U = DX - _R
    V = DY - _R
    mask = (U * U + V * V) <= (_RMAX * _RMAX)
    apx = num / np.sqrt(sa * var_up + 1e-12)
    apx = np.where(mask, apx, -2.0)

    # Pick distinct global coarse peaks.
    loc = (apx == nd.maximum_filter(apx, size=5, mode='nearest')) & mask
    ii, jj = np.nonzero(loc)
    if len(ii) == 0:
        ii, jj = np.unravel_index(np.argmax(apx), apx.shape)

    vals = apx[ii, jj]
    order = np.argsort(-vals)
    cands = []
    for k in order:
        u = jj[k] / float(q) - _R
        v = ii[k] / float(q) - _R
        if not cands or all((u - cu) ** 2 + (v - cv) ** 2 > 0.04
                            for cu, cv in cands):
            cands.append((float(u), float(v)))
        if len(cands) >= 12:
            break

    ig, jg = np.unravel_index(np.argmax(apx), apx.shape)
    ug = jg / float(q) - _R
    vg = ig / float(q) - _R
    if all((ug - cu) ** 2 + (vg - cv) ** 2 > 0.04 for cu, cv in cands):
        cands.append((float(ug), float(vg)))

    # Exact cubic-spline NCC of the central 24x24 for arbitrary shifts.
    bs = nd.spline_filter(b, order=3, mode='nearest')
    Yf = _YY.ravel()[None, :]
    Xf = _XX.ravel()[None, :]

    def exact(shifts):
        u = shifts[:, 0]
        v = shifts[:, 1]
        yy = Yf + v[:, None]
        xx = Xf + u[:, None]
        bp = nd.map_coordinates(bs, [yy, xx], order=3,
                                mode='nearest', prefilter=False)
        bp = bp - bp.mean(axis=1, keepdims=True)
        numx = bp @ acf
        den = np.sqrt(sa * np.einsum('ij,ij->i', bp, bp) + 1e-12)
        res = numx / den
        bad = (u * u + v * v) > (_RMAX * _RMAX + 1e-9)
        res[bad] = -2.0
        return res

    def refine(start, schedule):
        cur = np.asarray(start, dtype=float).copy()
        score = -2.0
        for h, n in schedule:
            offs = (np.arange(n, dtype=float) - (n - 1) / 2.0) * h
            oy, ox = np.meshgrid(offs, offs, indexing='ij')
            sh = np.stack([cur[0] + ox.ravel(), cur[1] + oy.ravel()], axis=1)
            sc = exact(sh)
            k = int(np.argmax(sc))
            cur = sh[k].copy()
            score = float(sc[k])
        return score, cur

    coarse_schedule = ((0.22, 7), (0.055, 5), (0.014, 5))
    best_score = -2.0
    best_p = np.array([0.0, 0.0], dtype=float)

    for u0, v0 in cands:
        sc, p = refine((u0, v0), coarse_schedule)
        if sc > best_score:
            best_score = sc
            best_p = p

    # Final local polish of the winner only.
    _, best_p = refine(best_p, ((0.004, 5), (0.001, 5)))

    return float(best_p[0]), float(best_p[1])
