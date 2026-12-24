import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

def _pyr(I, levels):
    out = [gaussian_filter(I, 0.8)]
    for _ in range(levels):
        out.append(gaussian_filter(out[-1], 1.0)[::2, ::2])
    return out

def _margin(shape):
    return 1 if min(shape) < 20 else 3

def _warp(Rk, s, shape, m):
    h, w = shape
    y0, y1 = m, h - m
    x0, x1 = m, w - m
    ys = np.arange(y0, y1, dtype=np.float64)[:, None] + np.zeros((1, x1 - x0))
    xs = np.arange(x0, x1, dtype=np.float64)[None, :] + np.zeros((y1 - y0, 1))
    B = map_coordinates(Rk, [ys, xs + s], order=1, mode='nearest')
    Rx = np.gradient(Rk, axis=1)
    J = map_coordinates(Rx, [ys, xs + s], order=1, mode='nearest')
    return B, J

def _lk(Lk, Rk, d, f, m, iters=8):
    h, w = Lk.shape
    A = Lk[m:h - m, m:w - m]
    s = 64.0 / f - d / f
    for _ in range(iters):
        B, J = _warp(Rk, s, Lk.shape, m)
        resid = A - B
        ds = float(np.sum(resid * J)) / (float(np.sum(J * J)) + 1e-6)
        s += ds
        if abs(ds) < 1e-4:
            break
    return 64.0 - s * f

def _ssd(Lk, Rk, d, f, m):
    h, w = Lk.shape
    A = Lk[m:h - m, m:w - m]
    s = 64.0 / f - d / f
    B, _ = _warp(Rk, s, Lk.shape, m)
    return float(np.mean((A - B) ** 2))

def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    LEVELS = 3
    PL = _pyr(L, LEVELS)
    PR = _pyr(R, LEVELS)

    k = LEVELS
    f = float(2 ** k)
    m = _margin(PL[k].shape)

    best_d, best_e = 0.0, np.inf
    for d0 in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0):
        dk = _lk(PL[k], PR[k], d0, f, m)
        dk = min(max(dk, -5.0), 65.0)
        e = _ssd(PL[k], PR[k], dk, f, m)
        if e < best_e:
            best_e, best_d = e, dk

    d = best_d
    for k in range(LEVELS - 1, -1, -1):
        f = float(2 ** k)
        m = _margin(PL[k].shape)
        d = _lk(PL[k], PR[k], d, f, m, iters=8)

    return float(min(max(d, 0.0), 60.0))
