import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Remove camera-side structures; only moving tracers remain.
    a = A - G
    b = B - G
    a -= np.median(a)
    b -= np.median(b)

    sc = np.sqrt(0.5 * (np.mean(a * a) + np.mean(b * b)))
    if not np.isfinite(sc) or sc < 1e-9:
        return 0.0, 0.0
    a /= sc
    b /= sc

    n, m = a.shape
    ctr = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :m].astype(float)
    x = (X - ctr) / 10.0
    y = (Y - ctr) / 10.0

    # Centre-weighted correlation gives a coarse integer displacement.
    r2 = (X - ctr) ** 2 + (Y - ctr) ** 2
    win = np.exp(-r2 / (2.0 * 17.0 ** 2))
    aa = nd.gaussian_filter(a, 1.0, mode='nearest') * win
    bb = nd.gaussian_filter(b, 1.0, mode='nearest')
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    R = 9
    Cc = n // 2
    S = C[Cc - R:Cc + R + 1, Cc - R:Cc + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u0 = (i - R) + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v0 = (j - R) + _p3(S[j - 1, i], S[j, i], S[j + 1, i])

    # p[0:6] = u coefficients, p[6:12] = v coefficients:
    # [1, x, y, x^2, xy, y^2].
    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    x2, y2, xy = x * x, y * y, x * y

    # (blur, spatial sigma, iterations, use quadratic terms)
    stages = (
        (1.4, 12.0, 5, False),
        (0.75, 10.0, 5, False),
        (0.0, 11.0, 6, True),
    )

    for blur, sig, its, quadratic in stages:
        if blur > 0.0:
            af = nd.gaussian_filter(a, blur, mode='nearest')
            bf = nd.gaussian_filter(b, blur, mode='nearest')
        else:
            af, bf = a, b

        ay, ax = np.gradient(af)
        bcoef = nd.spline_filter(bf, order=3, mode='nearest')
        spatial = np.exp(-r2 / (2.0 * sig * sig))

        if quadratic:
            idx = np.arange(12)
            ucols = [0, 1, 2, 3, 4, 5]
            vcols = [6, 7, 8, 9, 10, 11]
        else:
            ucols = [0, 1, 2]
            vcols = [6, 7, 8]
            idx = np.array([0, 1, 2, 6, 7, 8], dtype=int)

        for _ in range(its):
            U = (p[0] + p[1] * x + p[2] * y +
                 p[3] * x2 + p[4] * xy + p[5] * y2)
            V = (p[6] + p[7] * x + p[8] * y +
                 p[9] * x2 + p[10] * xy + p[11] * y2)

            yy = Y + V
            xx = X + U
            bw = nd.map_coordinates(
                bcoef, [yy, xx], order=3, mode='nearest', prefilter=False
            )
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - af

            inside = (
                (yy >= 1.0) & (yy <= n - 2.0) &
                (xx >= 1.0) & (xx <= m - 2.0)
            )
            scale = np.sqrt((spatial * r * r).sum() /
                            (spatial.sum() + 1e-12)) + 1e-9
            robust = 1.0 / (1.0 + (r / (2.2 * scale)) ** 2)
            w = (spatial * inside * robust).ravel()

            cols = []
            if quadratic:
                ux = [np.ones_like(x), x, y, x2, xy, y2]
                vx = [np.ones_like(x), x, y, x2, xy, y2]
            else:
                ux = [np.ones_like(x), x, y]
                vx = [np.ones_like(x), x, y]

            for k, bas in enumerate(ux):
                cols.append((gx * bas).ravel())
            for k, bas in enumerate(vx):
                cols.append((gy * bas).ravel())

            J = np.stack(cols, axis=1)
            # For affine stages, remove quadratic columns.
            if not quadratic:
                # cols order is [u0,ux,uy, v0,vx,vy] already
                pass

            H = J.T @ (J * w[:, None])
            g = J.T @ (w * r.ravel())

            # Light damping; curvature terms are damped more strongly.
            tr = np.trace(H) + 1e-12
            lam = np.full(J.shape[1], 1e-4 * tr / J.shape[1])
            if quadratic:
                lam[[3, 4, 5, 9, 10, 11]] = 8e-4 * tr / J.shape[1]
            H = H + np.diag(lam)

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, g, rcond=None)[0]

            if quadratic:
                dp[0] = np.clip(dp[0], -1.0, 1.0)
                dp[6] = np.clip(dp[6], -1.0, 1.0)
                dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.5, 0.5)
                dp[[3, 4, 5, 9, 10, 11]] = np.clip(
                    dp[[3, 4, 5, 9, 10, 11]], -0.35, 0.35
                )
                p += dp
            else:
                full = np.zeros(12, dtype=float)
                full[idx] = dp
                full[0] = np.clip(full[0], -1.0, 1.0)
                full[6] = np.clip(full[6], -1.0, 1.0)
                full[[1, 2, 7, 8]] = np.clip(
                    full[[1, 2, 7, 8]], -0.5, 0.5
                )
                p += full

            if abs(dp[0]) + abs(dp[6]) < 2e-3:
                break

    # Mean over the central 10 x 10 pixels.  In scaled coordinates
    # (<x^2>, <y^2>, <xy>) = (0.0825, 0.0825, 0).
    c2 = 0.0825
    u_mean = float(p[0] + (p[3] + p[5]) * c2)
    v_mean = float(p[6] + (p[9] + p[11]) * c2)
    return u_mean, v_mean
