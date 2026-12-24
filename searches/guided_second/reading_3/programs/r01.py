import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    # Robust normalization to the noise level (particles are sparse).
    med = np.median(D)
    sig = 1.4826 * np.median(np.abs(D - med)) + 1e-9
    D = (D - med) / sig
    # Remove residual broad illumination/background mismatch, retain particles.
    D = D - nd.gaussian_filter(D, 3.0)
    D = nd.gaussian_filter(D, 0.6)
    return np.clip(D, -30.0, 30.0)


def _pyr(D):
    d64 = nd.gaussian_filter(D, 0.8)[::2, ::2]
    d32 = nd.gaussian_filter(d64, 0.8)[::2, ::2]
    return [d32, d64, D]


def _global_init(A, B):
    n = A.shape[0]
    y, x = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    w = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2.0 * 25.0 ** 2))
    a = (A - A.mean()) * w
    b = (B - B.mean()) * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    h = n // 2
    R = 12
    S = C[h - R:h + R + 1, h - R:h + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v = (j - R) + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(u), float(v)


def _iter_level(A, B, u, v, sigma, iters):
    n = A.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    ay, ax = np.gradient(A)

    for _ in range(iters):
        Bw = nd.map_coordinates(B, [Y + v, X + u], order=1, mode="nearest")
        gyb, gxb = np.gradient(Bw)
        gx = 0.5 * (ax + gxb)
        gy = 0.5 * (ay + gyb)
        r = Bw - A

        valid = ((X + u >= 1.0) & (X + u <= n - 2.0) &
                 (Y + v >= 1.0) & (Y + v <= n - 2.0))

        # Mild robust weighting: suppress entering/leaving particles but keep
        # ordinary noisy residuals active.
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        c = max(2.5 * s, 0.35)
        ar = np.abs(r)
        wr = np.where(ar <= c, 1.0, c / (ar + 1e-9))
        w = wr * valid

        hxx = nd.gaussian_filter(w * gx * gx, sigma)
        hxy = nd.gaussian_filter(w * gx * gy, sigma)
        hyy = nd.gaussian_filter(w * gy * gy, sigma)
        bx = nd.gaussian_filter(-w * gx * r, sigma)
        by = nd.gaussian_filter(-w * gy * r, sigma)

        tr = hxx + hyy
        reg = 0.05 + 0.01 * tr
        hxx = hxx + reg
        hyy = hyy + reg

        det = hxx * hyy - hxy * hxy
        du = (hyy * bx - hxy * by) / (det + 1e-9)
        dv = (hxx * by - hxy * bx) / (det + 1e-9)

        du = np.clip(du, -1.5, 1.5)
        dv = np.clip(dv, -1.5, 1.5)
        u = u + du
        v = v + dv

    return u, v


def _solve(PA, PB):
    u0, v0 = _global_init(PA[-1], PB[-1])
    u = None
    v = None
    sigmas = (2.5, 3.0, 4.0)
    iters = (7, 6, 6)
    factors = (0.25, 0.5, 1.0)

    for lev, (A, B) in enumerate(zip(PA, PB)):
        n = A.shape[0]
        if u is None:
            u = np.full((n, n), u0 * factors[lev], float)
            v = np.full((n, n), v0 * factors[lev], float)
        else:
            u = nd.zoom(u, 2.0, order=1) * 2.0
            v = nd.zoom(v, 2.0, order=1) * 2.0
        u, v = _iter_level(A, B, u, v, sigmas[lev], iters[lev])
    return u, v


def estimate(A, B, G):
    PA = _pyr(_prep(A, G))
    PB = _pyr(_prep(B, G))

    uf, vf = _solve(PA, PB)
    ur, vr = _solve(PB, PA)

    # Enforce exact exchange antisymmetry.
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)

    # Mean over the central 10 x 10 pixels (centres 59..68).
    sl = slice(59, 69)
    return float(np.mean(u[sl, sl])), float(np.mean(v[sl, sl]))
