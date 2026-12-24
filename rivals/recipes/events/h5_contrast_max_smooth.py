import numpy as np
# Stronger hand-made baseline: contrast maximisation on a Gaussian-smoothed image of warped events (sigma 1 px, the usual practice), 50 px/s start grid, refined to 2 px/s
_g = np.exp(-0.5*(np.arange(-3, 4))**2); _g /= _g.sum(); _n = 88
_K = np.abs(np.fft.rfft2(np.pad(np.outer(_g, _g), ((0, _n-7), (0, _n-7)))))
def _var(x, y, t, u, v):
    a, b = x-u*t+_n/2, y-v*t+_n/2; i, j = np.floor(a), np.floor(b); fa, fb = a-i, b-j; ok = (i >= 0) & (j >= 0) & (i < _n-1) & (j < _n-1)
    k = (j*_n+i)[ok].astype(int); fa, fb = fa[ok], fb[ok]; N = _n*_n
    I = np.bincount(k, (1-fa)*(1-fb), N)+np.bincount(k+1, fa*(1-fb), N)+np.bincount(k+_n, (1-fa)*fb, N)+np.bincount(k+_n+1, fa*fb, N)
    F = np.fft.rfft2(I.reshape(_n, _n))*_K; P = np.abs(F)**2; P[:, 1:-1] *= 2; return P.sum()-P[0, 0]
def estimate(x, y, t, p):
    best = max((_var(x, y, t, u, v), float(u), float(v)) for u in range(-700, 701, 50) for v in range(-700, 701, 50)); s = 25.
    while s > 1.5:
        _, u0, v0 = best
        for du in (-s, 0, s):
            for dv in (-s, 0, s): best = max(best, (_var(x, y, t, u0+du, v0+dv), u0+du, v0+dv))
        s /= 2
    return best[1:]
