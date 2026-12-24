import numpy as np
# Strong hand-made method for the velocity at the centre: contrast maximisation (Gaussian-smoothed image of warped events, sigma 1 px, both polarities) with a Gaussian window of 12 px around the centre that
# travels with the motion; the contrast is normalised by the weight it collects; thorough search: 25 px/s grid, three starts, each climbed to 1.5 px/s; sigma 1.5, window 14
_g = np.exp(-0.5*(np.arange(-5, 6)/1.5)**2); _g /= _g.sum(); _n = 88
_K = np.abs(np.fft.rfft2(np.pad(np.outer(_g, _g), ((0, _n-11), (0, _n-11)))))
def _c(x, y, t, p, u, v, s2=2*14.0**2):
    X, Y = x-u*t, y-v*t; w = np.exp(-(X*X+Y*Y)/s2); a, b = X+_n/2, Y+_n/2; i, j = np.floor(a), np.floor(b); fa, fb = a-i, b-j; ok = (i >= 0) & (j >= 0) & (i < _n-1) & (j < _n-1); N = _n*_n; tot = 0.
    for q in (p > 0, p <= 0):
        m = ok & q; k = (j*_n+i)[m].astype(int); A, B, W = fa[m], fb[m], w[m]
        if not len(k): continue
        I = np.bincount(k, W*(1-A)*(1-B), N)+np.bincount(k+1, W*A*(1-B), N)+np.bincount(k+_n, W*(1-A)*B, N)+np.bincount(k+_n+1, W*A*B, N); F = np.fft.rfft2(I.reshape(_n, _n))*_K; P = np.abs(F)**2; P[:, 1:-1] *= 2; tot += P.sum()
    return tot/(w[ok].sum()**2+1e-9)
def estimate(x, y, t, p):
    f = lambda u, v: _c(x, y, t, p, u, v); g = sorted(((f(u, v), float(u), float(v)) for u in range(-500, 501, 25) for v in range(-300, 301, 25)), reverse=True); best = None
    for c in g[:1] + [q for q in g[1:40] if abs(q[1]-g[0][1]) + abs(q[2]-g[0][2]) > 60][:2]:       # three separate starts, each climbed to its top
        b = c
        for s in (12., 6., 3., 1.5):
            for _ in range(6):
                n = max([b] + [(f(b[1]+i*s, b[2]+j*s), b[1]+i*s, b[2]+j*s) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
                if n == b: break
                b = n
        best = b if best is None else max(best, b)
    return best[1:]
