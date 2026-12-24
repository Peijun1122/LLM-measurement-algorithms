import numpy as np
# Strong hand-made method for the velocity at the centre: contrast maximisation (Gaussian-smoothed image of warped events, sigma 1 px, both polarities) with a Gaussian window of 12 px around the centre that
# travels with the motion; the contrast is normalised by the weight it collects; start grid 50 px/s, refined to 1.5 px/s
_g = np.exp(-0.5*(np.arange(-3, 4))**2); _g /= _g.sum(); _n = 88
_K = np.abs(np.fft.rfft2(np.pad(np.outer(_g, _g), ((0, _n-7), (0, _n-7)))))
def _c(x, y, t, p, u, v, s2=2*12.0**2):
    X, Y = x-u*t, y-v*t; w = np.exp(-(X*X+Y*Y)/s2); a, b = X+_n/2, Y+_n/2; i, j = np.floor(a), np.floor(b); fa, fb = a-i, b-j; ok = (i >= 0) & (j >= 0) & (i < _n-1) & (j < _n-1); N = _n*_n; tot = 0.
    for q in (p > 0, p <= 0):
        m = ok & q; k = (j*_n+i)[m].astype(int); A, B, W = fa[m], fb[m], w[m]
        if not len(k): continue
        I = np.bincount(k, W*(1-A)*(1-B), N)+np.bincount(k+1, W*A*(1-B), N)+np.bincount(k+_n, W*(1-A)*B, N)+np.bincount(k+_n+1, W*A*B, N); F = np.fft.rfft2(I.reshape(_n, _n))*_K; P = np.abs(F)**2; P[:, 1:-1] *= 2; tot += P.sum()
    return tot/(w[ok].sum()**2+1e-9)
def estimate(x, y, t, p):
    best = max((_c(x, y, t, p, u, v), float(u), float(v)) for u in range(-500, 501, 50) for v in range(-300, 301, 50)); s = 25.
    while s > 1.2:
        _, u0, v0 = best
        for du in (-s, 0, s):
            for dv in (-s, 0, s): best = max(best, (_c(x, y, t, p, u0+du, v0+dv), u0+du, v0+dv))
        s /= 2
    return best[1:]

# ---- the program above reads 64x64 pixels and 50 ms; here it gets the central 64x64 pixels and 100 ms, with time compressed into its 50 ms and the answer scaled back
_small = estimate
def estimate(x, y, t, p):
    x, y, t, p = (np.asarray(q, float) for q in (x, y, t, p)); k = (np.abs(t) <= 0.05) & (np.abs(x) < 32) & (np.abs(y) < 32); r = .025 / 0.05
    u, v = _small(x[k], y[k], t[k] * r, p[k]); return float(u) * r, float(v) * r
