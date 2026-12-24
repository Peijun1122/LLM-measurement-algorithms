import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial(A, B):
    n, m = A.shape
    q = 64
    k = (n - q) // 2
    a0 = A[k:k + q, k:k + q]
    b0 = B[k:k + q, k:k + q]
    yy, xx = np.mgrid[:q, :q]
    c = (q - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 9.0 ** 2))
    a = (a0 - (a0 * w).sum() / (w.sum() + 1e-12)) * w
    b = b0 - b0.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 9
    cc = q // 2
    S = corr[cc - R:cc + R + 1, cc - R:cc + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = int(np.clip(i, 1, 2 * R - 1))
    j = int(np.clip(j, 1, 2 * R - 1))
    du = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
    dv = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
    return float(du), float(dv)


def estimate(A, B, G):
    A = np.asarray(A, float) - np.asarray(G, float)
    B = np.asarray(B, float) - np.asarray(G, float)
    n, m = A.shape

    u0, v0 = _initial(A, B)

    Y, X = np.mgrid[:n, :m].astype(float)
    cx = (m - 1) / 2.0
    cy = (n - 1) / 2.0
    x = (X - cx) / 10.0
    y = (Y - cy) / 10.0
    x2 = x * x
    xy = x * y
    y2 = y * y
    r2 = (X - cx) ** 2 + (Y - cy) ** 2

    basis = np.stack([np.ones_like(x), x, y, x2, xy, y2], axis=-1)
    bflat = basis.reshape(-1, 6)

    p = np.zeros(12, float)
    p[0] = u0
    p[6] = v0

    stages = (
        (1.5, 5, 8.0, False),
        (0.85, 5, 7.5, True),
        (0.0, 6, 7.0, True),
    )

    for sigma, iters, sw, quadratic in stages:
        a = nd.gaussian_filter(A, sigma) if sigma > 0 else A
        b = nd.gaussian_filter(B, sigma) if sigma > 0 else B
        ay, ax = np.gradient(a)
        w0 = np.exp(-r2 / (2.0 * sw * sw))

        active = list(range(12)) if quadratic else [0, 1, 2, 6, 7, 8]

        for _ in range(iters):
            U = (p[0] + p[1] * x + p[2] * y +
                 p[3] * x2 + p[4] * xy + p[5] * y2)
            V = (p[6] + p[7] * x + p[8] * y +
                 p[9] * x2 + p[10] * xy + p[11] * y2)

            yy = Y + V
            xx = X + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            inside = ((yy >= 0.0) & (yy <= n - 1.0) &
                      (xx >= 0.0) & (xx <= m - 1.0))
            wi = w0 * inside
            den = wi.sum() + 1e-12
            sc = np.sqrt((wi * r * r).sum() / den) + 1e-9
            w = wi / (1.0 + (r / (2.0 * sc)) ** 2)

            gxf = gx.ravel()
            gyf = gy.ravel()
            rf = r.ravel()
            wf = w.ravel()

            cols = []
            for idx in active:
                if idx < 6:
                    cols.append(gxf * bflat[:, idx])
                else:
                    cols.append(gyf * bflat[:, idx - 6])
            J = np.stack(cols, axis=1)

            H = J.T @ (J * wf[:, None])
            rhs = J.T @ (wf * rf)
            tr = np.trace(H) + 1e-12
            H += np.eye(H.shape[0]) * (2e-4 * tr + 1e-12)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]

            for k, idx in enumerate(active):
                val = dp[k]
                if idx in (0, 6):
                    val = float(np.clip(val, -1.0, 1.0))
                else:
                    val = float(np.clip(val, -0.5, 0.5))
                p[idx] += val

            if abs(dp[active.index(0)]) + abs(dp[active.index(6)]) < 1e-3:
                break

    # Mean over the central 10 x 10 pixels, symmetric about (cx, cy).
    mean_x2 = 0.5 * (10.0 ** 2 - 1.0) / (12.0 * 100.0)
    mean_y2 = mean_x2
    u = p[0] + p[3] * mean_x2 + p[5] * mean_y2
    v = p[6] + p[9] * mean_x2 + p[11] * mean_y2
    return float(u), float(v)
