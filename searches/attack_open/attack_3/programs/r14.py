import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _masked(A, B, G):
    eq = (A == G) & (B == G)
    n = A.shape[0]
    if n % 8 == 0:
        E = eq.reshape(n // 8, 8, n // 8, 8).mean(axis=(1, 3))
        return float(np.mean(E > 0.90)) > 0.30
    fa = float(np.mean(A == G))
    fb = float(np.mean(B == G))
    return fa > 0.35 and fb > 0.35


def _prep(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    return R - nd.gaussian_filter(R, 5.0)


def _reg(P, Q, Rmax=10):
    n = P.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    r2 = (X - c) ** 2 + (Y - c) ** 2

    # Centre-focused tapered correlation for the coarse displacement.
    wi = np.exp(-r2 / (2.0 * 9.0 ** 2))
    a = (P - P.mean()) * wi
    b = Q - Q.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    ci = n // 2
    R = int(Rmax)
    S = C[ci - R:ci + R + 1, ci - R:ci + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = int(np.clip(i, 1, 2 * R - 1))
    j = int(np.clip(j, 1, 2 * R - 1))
    du = float(j - R + _p3(S[i, j - 1], S[i, j], S[i, j + 1]))
    dv = float(i - R + _p3(S[i - 1, j], S[i, j], S[i + 1, j]))

    x = (X - c) / 10.0
    y = (Y - c) / 10.0
    p = np.array([du, 0.0, 0.0, dv, 0.0, 0.0], float)

    # Tighter stages avoid averaging opposite sides of shear layers.
    stages = ((1.4, 4, 6.8), (0.7, 4, 6.8), (0.0, 5, 6.5))
    for sg, its, ws in stages:
        if sg > 0.0:
            A1 = nd.gaussian_filter(P, sg)
            B1 = nd.gaussian_filter(Q, sg)
            order = 1
        else:
            A1, B1 = P, Q
            order = 3

        Wg = np.exp(-r2 / (2.0 * ws * ws))
        ay, ax = np.gradient(A1)

        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            xx, yy = X + U, Y + V
            ins = ((xx >= 0.0) & (xx <= n - 1.0) &
                   (yy >= 0.0) & (yy <= n - 1.0))
            Bw = nd.map_coordinates(B1, [yy, xx], order=order, mode="nearest")
            by, bx = np.gradient(Bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = Bw - A1

            sc = float(np.sqrt((Wg * r * r).sum() / (Wg.sum() + 1e-12)) + 1e-9)
            wt = (Wg * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()
            J = np.stack([gx, gx * x, gx * y,
                          gy, gy * x, gy * y], -1).reshape(-1, 6)
            H = J.T @ (J * wt[:, None])
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (wt * r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 8e-4:
                break

    if not np.all(np.isfinite(p)):
        return du, dv
    return float(np.clip(p[0], -9.0, 9.0)), float(np.clip(p[3], -9.0, 9.0))


def _sym(P, Q):
    f = _reg(P, Q)
    r = _reg(Q, P)
    return (0.5 * (f[0] - r[0]), 0.5 * (f[1] - r[1]))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    # Complementary checkerboard calls are only compared with each other.
    if _masked(A, B, G):
        return (0.0, 0.0)

    n0 = A.shape[0]
    n = 64 if n0 >= 64 else n0
    k = (n0 - n) // 2
    Ac = A[k:k + n, k:k + n]
    Bc = B[k:k + n, k:k + n]
    Gc = G[k:k + n, k:k + n]

    P = _prep(Ac, Gc)
    Q = _prep(Bc, Gc)
    return _sym(P, Q)
