import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= np.median(D)
    H = D - nd.gaussian_filter(D, 4.0)
    H = nd.gaussian_filter(H, 0.55)
    s = 1.4826 * np.median(np.abs(H - np.median(H))) + 1e-9
    return H / s


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(A, B, sig):
    n = A.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * sig * sig))
    a = A * w
    b = B * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    h = n // 2
    R = 11
    S = C[h - R:h + R + 1, h - R:h + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v = (j - R) + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))


def _basis(x, y, K):
    if K == 3:
        return np.stack([np.ones_like(x), x, y], axis=1)
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)


def _level(A, B, p, K, iters, xs, ys, Xn, Yn, wbase, S):
    Acoef = nd.spline_filter(A, 3, mode="nearest")
    Bcoef = nd.spline_filter(B, 3, mode="nearest")
    gxA, gyA = np.gradient(A)
    gxB, gyB = np.gradient(B)

    Bm = _basis(Xn, Yn, K)
    n = A.shape[0]
    lim = np.array([1.5, 0.8, 0.8, 0.4, 0.4, 0.4])[:K]

    for _ in range(iters):
        U = Bm @ p[:K]
        V = Bm @ p[K:2 * K]

        xa = xs - 0.5 * U
        ya = ys - 0.5 * V
        xb = xs + 0.5 * U
        yb = ys + 0.5 * V

        valid = ((xa > 1.5) & (xa < n - 2.5) &
                 (xb > 1.5) & (xb < n - 2.5) &
                 (ya > 1.5) & (ya < n - 2.5) &
                 (yb > 1.5) & (yb < n - 2.5)).astype(float)

        Aw = nd.map_coordinates(Acoef, [ya, xa], order=3,
                                prefilter=False, mode="nearest")
        Bw = nd.map_coordinates(Bcoef, [yb, xb], order=3,
                                prefilter=False, mode="nearest")

        axw = nd.map_coordinates(gxA, [ya, xa], order=1, mode="nearest")
        ayw = nd.map_coordinates(gyA, [ya, xa], order=1, mode="nearest")
        bxw = nd.map_coordinates(gxB, [yb, xb], order=1, mode="nearest")
        byw = nd.map_coordinates(gyB, [yb, xb], order=1, mode="nearest")

        gx = 0.5 * (axw + bxw)
        gy = 0.5 * (ayw + byw)
        r = Bw - Aw

        wv = wbase * valid
        sden = float(np.sum(wv)) + 1e-12
        sc = np.sqrt(float(np.sum(wv * r * r)) / sden)
        c = 2.5 * max(sc, 0.45)
        wr = 1.0 / (1.0 + (r / c) ** 2)
        w = wv * wr

        wgx2 = w * gx * gx
        wgy2 = w * gy * gy
        wgxy = w * gx * gy

        H = np.empty((2 * K, 2 * K), float)
        H[:K, :K] = Bm.T @ (Bm * wgx2[:, None])
        H[:K, K:] = Bm.T @ (Bm * wgxy[:, None])
        H[K:, :K] = H[:K, K:].T
        H[K:, K:] = Bm.T @ (Bm * wgy2[:, None])

        rhs = np.concatenate([
            -(Bm.T @ (w * gx * r)),
            -(Bm.T @ (w * gy * r))
        ])

        tr = np.trace(H) / (2.0 * K) + 1e-12
        reg = np.eye(2 * K) * (1e-4 * tr + 1e-3)
        if K == 6:
            for idx in (3, 4, 5, 9, 10, 11):
                reg[idx, idx] += 0.012 * tr

        try:
            dp = np.linalg.solve(H + reg, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break

        dpu = np.clip(dp[:K], -lim, lim)
        dpv = np.clip(dp[K:2 * K], -lim, lim)
        dp = np.concatenate([dpu, dpv])
        p = p + dp

        if np.max(np.abs(dp)) < 5e-3:
            break

    return p


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    PA = _prep(A, G)
    PB = _prep(B, G)

    n = PA.shape[0]
    c = (n - 1) / 2.0

    mxA = nd.maximum_filter(PA, 3)
    mxB = nd.maximum_filter(PB, 3)
    cntA = int(np.sum((PA == mxA) & (PA > 4.0)))
    cntB = int(np.sum((PB == mxB) & (PB > 4.0)))
    cnt = max(40.0, 0.5 * (cntA + cntB))

    sig_w = float(np.clip(18.0 * np.sqrt(160.0 / cnt), 9.0, 22.0))
    sig_corr = float(np.clip(1.25 * sig_w, 12.0, 27.0))

    u0, v0 = _init_shift(PA, PB, sig_corr)

    Y, X = np.mgrid[:n, :n].astype(float)
    dx = X - c
    dy = Y - c
    Rmax = min(60.0, 3.2 * sig_w)
    sel = (dx * dx + dy * dy) <= Rmax * Rmax

    xs = X[sel]
    ys = Y[sel]
    wbase = np.exp(-((xs - c) ** 2 + (ys - c) ** 2) /
                   (2.0 * sig_w * sig_w))
    S = sig_w
    Xn = (xs - c) / S
    Yn = (ys - c) / S

    # Coarse affine stage.
    Ac = nd.gaussian_filter(PA, 1.0)
    Bc = nd.gaussian_filter(PB, 1.0)
    p3 = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    p3 = _level(Ac, Bc, p3, 3, 6, xs, ys, Xn, Yn, wbase, S)

    # Fine quadratic stage.
    p6 = np.zeros(12, float)
    p6[0:3] = p3[0:3]
    p6[6:9] = p3[3:6]
    Af = nd.gaussian_filter(PA, 0.25)
    Bf = nd.gaussian_filter(PB, 0.25)
    p6 = _level(Af, Bf, p6, 6, 7, xs, ys, Xn, Yn, wbase, S)

    # Mean of the quadratic displacement field over the central 10 x 10.
    q = 8.25 / (S * S)
    u = p6[0] + q * (p6[3] + p6[5])
    v = p6[6] + q * (p6[9] + p6[11])
    if not np.isfinite(u) or not np.isfinite(v):
        return u0, v0
    return float(u), float(v)
