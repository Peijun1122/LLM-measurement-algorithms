import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

_S24 = 52
_SZ = 24
_R = 9
_L = 2 * _R + 1
_RMAX = 8.2

_YY, _XX = np.mgrid[_S24:_S24 + _SZ, _S24:_S24 + _SZ].astype(float)
_YF = _YY.ravel()
_XF = _XX.ravel()


def _box_sums(M, size):
    H0, W0 = M.shape
    cs = np.zeros((H0 + 1, W0 + 1), dtype=float)
    cs[1:, 1:] = M.cumsum(0).cumsum(1)
    Hy = H0 - size + 1
    Hx = W0 - size + 1
    return (cs[size:size + Hy, size:size + Hx]
            - cs[0:Hy, size:size + Hx]
            - cs[size:size + Hy, 0:Hx]
            + cs[0:Hy, 0:Hx])


def _table(a, b, S, size):
    ap = a[S:S + size, S:S + size]
    ac = ap - ap.mean()
    sa = float(np.dot(ac.ravel(), ac.ravel())) + 1e-12
    lo = max(0, S - _R)
    hi = min(b.shape[0], S + size + _R)
    reg = b[lo:hi, lo:hi]
    if reg.shape[0] < size or reg.shape[1] < size:
        return None
    win = sliding_window_view(reg, (size, size))
    num = np.tensordot(win, ac, axes=([2, 3], [0, 1]))
    s1 = _box_sums(reg, size)
    s2 = _box_sums(reg * reg, size)
    var = np.maximum(s2 - s1 * s1 / float(size * size), 0.0)
    tab = num / np.sqrt(sa * var + 1e-12)
    oy = S - lo
    ox = S - lo
    return tab[oy - _R if oy >= _R else 0:oy + _R + 1,
               ox - _R if ox >= _R else 0:ox + _R + 1]


def _parab(l, m, r):
    d = l - 2.0 * m + r
    good = d < -1e-12
    q = np.where(good, 0.5 * (l - r) / np.where(good, d, -1.0), 0.0)
    return np.clip(q, -0.6, 0.6)


def _add_peaks(tab, cands, nmax, offset=S_24_OFF if False else 0):
    if tab is None or tab.size == 0:
        return
    mx = nd.maximum_filter(tab, size=3, mode='nearest')
    ii, jj = np.nonzero(tab == mx)
    if len(ii) == 0:
        return
    order = np.argsort(-tab[ii, jj])
    h, w = tab.shape
    cy = h // 2
    cx = w // 2
    for q in order:
        i = int(ii[q])
        j = int(jj[q])
        if not (0 < i < h - 1 and 0 < j < w - 1):
            continue
        du = float(_parab(tab[i, j - 1], tab[i, j], tab[i, j + 1]))
        dv = float(_parab(tab[i - 1, j], tab[i, j], tab[i + 1, j]))
        cands.append((float(j - cx + du), float(i - cy + dv)))
        if len(cands) >= nmax:
            return


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    # Nonnegative background-subtracted particle images: camera noise around
    # zero is suppressed instead of being allowed to dominate sparse windows.
    a = np.clip(A - G, 0.0, None)
    b = np.clip(B - G, 0.0, None)

    raw = []

    # Multiple scales propose candidate basins; all are finally judged by the
    # exact central-24 objective.
    _add_peaks(_table(a, b, _S24, 24), raw, 7)
    _add_peaks(_table(a, b, 48, 32), raw, 4)
    _add_peaks(_table(a, b, 42, 44), raw, 3)

    # Full-window unweighted correlation proposes coherent surrounding motion.
    aw = a - a.mean()
    bw = b - b.mean()
    c = np.fft.fftshift(np.fft.irfft2(
        np.conj(np.fft.rfft2(aw)) * np.fft.rfft2(bw), s=(128, 128)))
    h = 64
    sub = c[h - _R:h + _R + 1, h - _R:h + _R + 1]
    i, j = np.unravel_index(np.argmax(sub), sub.shape)
    raw.append((float(j - _R), float(i - _R)))
    raw.append((0.0, 0.0))

    cands = []
    for u, v in raw:
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        r = float(np.hypot(u, v))
        if r > _RMAX:
            u *= _RMAX / r
            v *= _RMAX / r
        if all((u - cu) ** 2 + (v - cv) ** 2 > 0.38 ** 2 for cu, cv in cands):
            cands.append((float(u), float(v)))
        if len(cands) >= 12:
            break
    if not cands:
        cands = [(0.0, 0.0)]

    # Exact continuous normalised correlation on the central 24x24.
    bs = nd.spline_filter(b, order=3, mode='nearest')
    a24 = a[_S24:_S24 + _SZ, _S24:_S24 + _SZ]
    ac = a24 - a24.mean()
    acf = ac.ravel()
    sa = float(np.dot(acf, acf)) + 1e-12

    def exact(shifts):
        u = shifts[:, 0]
        v = shifts[:, 1]
        yy = _YF[None, :] + v[:, None]
        xx = _XF[None, :] + u[:, None]
        bp = nd.map_coordinates(bs, [yy, xx], order=3,
                                mode='nearest', prefilter=False)
        bp = bp - bp.mean(axis=1, keepdims=True)
        num = bp @ acf
        sb = np.einsum('ij,ij->i', bp, bp)
        val = num / np.sqrt(sa * sb + 1e-12)
        bad = (u * u + v * v) > (_RMAX * _RMAX + 1e-9)
        val[bad] = -2.0
        return val

    cur = np.asarray(cands, dtype=float)

    # Batched coarse-to-fine coordinate search around every candidate basin.
    for step, n in ((0.24, 5), (0.060, 5), (0.015, 5), (0.0040, 5)):
        offs = (np.arange(n, dtype=float) - (n - 1) / 2.0) * step
        oy, ox = np.meshgrid(offs, offs, indexing='ij')
        offs2 = np.stack([ox.ravel(), oy.ravel()], axis=1)
        K = len(cur)
        sh = cur[:, None, :] + offs2[None, :, :]
        sc = exact(sh.reshape(-1, 2)).reshape(K, -1)
        take = np.argmax(sc, axis=1)
        cur = sh[np.arange(K), take]

    sc = exact(cur)
    best = cur[int(np.argmax(sc))].copy()

    # Final tight polish of the winner.
    offs = (np.arange(5, dtype=float) - 2.0) * 0.0012
    oy, ox = np.meshgrid(offs, offs, indexing='ij')
    sh = best[None, :] + np.stack([ox.ravel(), oy.ravel()], axis=1)
    sc = exact(sh)
    best = sh[int(np.argmax(sc))]

    r = float(np.hypot(best[0], best[1]))
    if r > _RMAX:
        best *= _RMAX / r
    return float(best[0]), float(best[1])
