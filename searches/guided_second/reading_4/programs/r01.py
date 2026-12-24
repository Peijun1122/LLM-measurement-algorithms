import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial(a, b):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = 0.5 * (n - 1)
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 12.0 ** 2))
    sw = np.sqrt(w)
    aa = (a - np.median(a)) * sw
    bb = (b - np.median(b)) * sw
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    R = 11
    q = n // 2
    S = C[q - R:q + R + 1, q - R:q + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    du = _p3(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < 2 * R else 0.0
    dv = _p3(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < 2 * R else 0.0
    return float(i - R + du), float(j - R + dv)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    a_full = A - G
    b_full = B - G

    k = 16
    n = 96
    a = a_full[k:k + n, k:k + n]
    b = b_full[k:k + n, k:k + n]

    a = nd.gaussian_filter(a, 0.8)
    b = nd.gaussian_filter(b, 0.8)
    u0, v0 = _initial(a, b)

    yy, xx = np.mgrid[:n, :n].astype(float)
    c = 0.5 * (n - 1)
    xn = (xx - c) / 10.0
    yn = (yy - c) / 10.0
    r2 = (xx - c) ** 2 + (yy - c) ** 2

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    stages = (
        (1.6, 15.0, 4),
        (0.8, 10.0, 4),
        (0.0, 7.0, 5),
    )

    for sg, sigma, iters in stages:
        if sg > 0:
            aa = nd.gaussian_filter(a, sg)
            bb = nd.gaussian_filter(b, sg)
        else:
            aa, bb = a, b

        w0 = np.exp(-r2 / (2.0 * sigma * sigma))

        for _ in range(iters):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn

            yA = yy - 0.5 * V
            xA = xx - 0.5 * U
            yB = yy + 0.5 * V
            xB = xx + 0.5 * U

            Aw = nd.map_coordinates(aa, [yA, xA], order=3, mode='nearest')
            Bw = nd.map_coordinates(bb, [yB, xB], order=3, mode='nearest')

            gyA, gxA = np.gradient(Aw)
            gyB, gxB = np.gradient(Bw)
            gx = 0.5 * (gxA + gxB)
            gy = 0.5 * (gyA + gyB)
            r = Bw - Aw

            ins = (
                (yA >= 0) & (yA <= n - 1) &
                (xA >= 0) & (xA <= n - 1) &
                (yB >= 0) & (yB <= n - 1) &
                (xB >= 0) & (xB <= n - 1)
            )
            ww = w0 * ins
            denom = ww.sum() + 1e-12
            sc = np.sqrt((ww * r * r).sum() / denom) + 1e-9
            w = ww / (1.0 + (r / (2.0 * sc)) ** 2)

            J = np.stack(
                [gx, gx * xn, gx * yn, gy, gy * xn, gy * yn], axis=-1
            ).reshape(-1, 6)

            wv = w.ravel()
            H = J.T @ (J * wv[:, None])
            g = J.T @ (wv * r.ravel())
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-10)

            dp = -np.linalg.solve(H, g)
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.4, 0.4)
            p += dp

            if np.max(np.abs(dp)) < 1e-3:
                break

    return float(p[0]), float(p[3])
