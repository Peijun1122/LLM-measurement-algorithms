import numpy as np
from scipy import ndimage as nd


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    def prep(I):
        D = I - G
        P = nd.gaussian_filter(D, 0.70) - nd.gaussian_filter(D, 3.40)
        med = np.median(P)
        sc = 1.4826 * np.median(np.abs(P - med)) + 1e-9
        return (P - med) / sc

    PA = prep(A)
    PB = prep(B)

    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2

    # Initial translation from a centre-localised correlation.
    win = np.exp(-r2 / (2.0 * 17.0 ** 2))
    m = float((PA * win).sum() / (win.sum() + 1e-12))
    aw = (PA - m) * win
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(PB)).real
    )

    R = 10
    cc = n // 2
    S = C[cc - R:cc + R + 1, cc - R:cc + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)

    def qpar(l, v, r):
        d = l - 2.0 * v + r
        if d >= -1e-12:
            return 0.0
        return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))

    dx = qpar(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1]) if 0 < ii < S.shape[1] - 1 else 0.0
    dy = qpar(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii]) if 0 < jj < S.shape[0] - 1 else 0.0
    u0 = (ii - R) + dx
    v0 = (jj - R) + dy

    # Affine displacement:
    # u(x,y) = p0 + p1*xn + p2*yn,  v(x,y) = p3 + p4*xn + p5*yn
    xn = (X - c) / 16.0
    yn = (Y - c) / 16.0
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    scales = ((1.60, 5, 17.0), (0.80, 5, 15.0), (0.00, 6, 13.0))

    for sg, niter, sigma in scales:
        As = nd.gaussian_filter(PA, sg) if sg > 0 else PA
        Bs = nd.gaussian_filter(PB, sg) if sg > 0 else PB
        Bf = nd.spline_filter(Bs, order=3, mode='nearest')
        gyA, gxA = np.gradient(As)
        wsp = np.exp(-r2 / (2.0 * sigma * sigma))
        central_mask = wsp > 0.12

        for _ in range(niter):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            yy = Y + V
            xx = X + U

            Bw = nd.map_coordinates(
                Bf, [yy, xx], order=3, mode='nearest', prefilter=False
            )
            gyB, gxB = np.gradient(Bw)
            gx = 0.5 * (gxA + gxB)
            gy = 0.5 * (gyA + gyB)

            inside = (xx >= 0.0) & (xx <= n - 1.0) & (yy >= 0.0) & (yy <= n - 1.0)
            r = Bw - As

            rr = r[central_mask]
            med = float(np.median(rr))
            sc = 1.4826 * float(np.median(np.abs(rr - med))) + 1e-9
            sc = max(sc, 0.22)
            r = r - med

            wt = wsp * inside.astype(float) / (1.0 + (r / (2.0 * sc)) ** 2)
            sw = float(wt.sum()) + 1e-9

            J = np.stack(
                [gx, gx * xn, gx * yn, gy, gy * xn, gy * yn], axis=-1
            ).reshape(-1, 6)
            wv = wt.ravel()
            rv = r.ravel()

            H = J.T @ (J * wv[:, None])
            rhs = J.T @ (wv * rv)

            reg = sw * np.array(
                [1e-6, 4e-4, 4e-4, 1e-6, 4e-4, 4e-4], float
            )
            H += np.diag(reg) + 1e-10 * np.eye(6)

            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break

            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -0.9, 0.9)
            dp[3] = np.clip(dp[3], -0.9, 0.9)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.7, 0.7)
            p += dp

            p[0] = np.clip(p[0], -9.5, 9.5)
            p[3] = np.clip(p[3], -9.5, 9.5)
            p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -4.0, 4.0)

            if max(abs(dp[0]), abs(dp[3]), abs(dp[1]), abs(dp[4])) < 8e-4:
                break

    u = float(np.clip(p[0], -10.0, 10.0))
    v = float(np.clip(p[3], -10.0, 10.0))
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(np.clip(u0, -10.0, 10.0)), float(np.clip(v0, -10.0, 10.0))
    return u, v
