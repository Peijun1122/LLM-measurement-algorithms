import numpy as np
from scipy import ndimage as nd


def _highpass(X, G):
    d = np.asarray(X, float) - np.asarray(G, float)
    d = nd.gaussian_filter(d, 0.7)
    return d - nd.gaussian_filter(d, 8.0)


def _prep_pair(A, B, G):
    da = _highpass(A, G)
    db = _highpass(B, G)
    ma = np.median(da)
    da = da - ma
    db = db - ma
    mad = 1.4826 * np.median(np.abs(da - np.median(da))) + 1e-9
    s = max(6.0 * mad, 1e-9)
    za = np.arcsinh(da / s)
    zb = np.arcsinh(db / s)
    return za, zb


def _pyramid(img, levels):
    p = [img]
    for _ in range(levels - 1):
        p.append(nd.gaussian_filter(p[-1], 1.0)[::2, ::2])
    return p[::-1]


def _run_level(a, b, U, V, sig, iters):
    h, w = a.shape
    Y, X = np.mgrid[:h, :w].astype(float)
    cb = nd.spline_filter(b, 3, mode='nearest')
    ay, ax = np.gradient(a)

    for _ in range(iters):
        bw = nd.map_coordinates(cb, [Y + V, X + U], order=3,
                                mode='nearest', prefilter=False)
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - a

        rms = np.sqrt(np.mean(r * r)) + 1e-8
        madv = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-8
        sc = max(0.35 * rms, madv)
        wt = 1.0 / np.sqrt(1.0 + (r / (1.5 * sc)) ** 2)

        st = np.stack([
            wt * gx * gx,
            wt * gx * gy,
            wt * gy * gy,
            -wt * gx * r,
            -wt * gy * r
        ])
        st = nd.gaussian_filter(st, sigma=(0.0, sig, sig), mode='nearest')
        Sxx, Sxy, Syy, Bx, By = st[0], st[1], st[2], st[3], st[4]

        tr = Sxx + Syy
        medtr = np.median(tr) + 1e-8
        lam = 0.02 * tr + 0.05 * medtr + 1e-8
        a11 = Sxx + lam
        a22 = Syy + lam
        det = np.maximum(a11 * a22 - Sxy * Sxy, 1e-12)

        du = (Bx * a22 - By * Sxy) / det
        dv = (By * a11 - Bx * Sxy) / det

        lim = 0.55 if h <= 8 else 0.9
        du = np.clip(du, -lim, lim)
        dv = np.clip(dv, -lim, lim)
        du = np.where(np.isfinite(du), du, 0.0)
        dv = np.where(np.isfinite(dv), dv, 0.0)

        U = U + du
        V = V + dv

    return U, V


def estimate(A, B, G):
    # central 64x64: enough context for search, but final flow support stays local
    sl = slice(32, 96)
    Ac = np.asarray(A, float)[sl, sl]
    Bc = np.asarray(B, float)[sl, sl]
    Gc = np.asarray(G, float)[sl, sl]

    a, b = _prep_pair(Ac, Bc, Gc)
    levels = 5
    pa = _pyramid(a, levels)
    pb = _pyramid(b, levels)

    U = np.zeros_like(pa[0])
    V = np.zeros_like(pa[0])
    sigmas = (1.2, 1.5, 1.7, 1.8, 1.8)
    iters = (10, 8, 6, 5, 6)

    for lev, (aa, bb) in enumerate(zip(pa, pb)):
        h, w = aa.shape
        if lev > 0:
            ry = h / U.shape[0]
            rx = w / U.shape[1]
            U = nd.zoom(U, (ry, rx), order=1) * rx
            V = nd.zoom(V, (ry, rx), order=1) * ry
            if U.shape != (h, w):
                U = U[:h, :w]
                V = V[:h, :w]
        U, V = _run_level(aa, bb, U, V, sigmas[lev], iters[lev])

    # central 10x10 of the full 128x128 frame -> rows/cols 27:37 in this crop
    return float(U[27:37, 27:37].mean()), float(V[27:37, 27:37].mean())
