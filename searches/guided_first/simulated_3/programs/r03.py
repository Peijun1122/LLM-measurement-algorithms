import numpy as np
from scipy import ndimage as nd


def _par3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    n = A.shape[0]
    cx = (n - 1) / 2.0
    cy = (n - 1) / 2.0

    def prep(I):
        z = I - G
        z = z - nd.gaussian_filter(z, 4.0, mode='nearest')
        z = z - np.median(z)
        mad = 1.4826 * np.median(np.abs(z)) + 1e-9
        return np.maximum(z - 0.35 * mad, 0.0)

    A0 = prep(A)
    B0 = prep(B)

    Yg, Xg = np.mgrid[:n, :n].astype(float)
    rr = (Xg - cx) ** 2 + (Yg - cy) ** 2

    # Coarse displacement from a centre-weighted correlation of the tracer maps.
    wa = np.exp(-rr / (2.0 * 18.0 * 18.0))
    ac = nd.gaussian_filter(A0, 0.6, mode='nearest') * wa
    bc = nd.gaussian_filter(B0, 0.6, mode='nearest') * wa
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(ac)) * np.fft.fft2(bc)).real
    )
    c = n // 2
    R = 10
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    py = c - R + iy
    px = c - R + ix
    u0 = px - c
    v0 = py - c
    if 0 < px < n - 1:
        u0 += _par3(C[py, px - 1], C[py, px], C[py, px + 1])
    if 0 < py < n - 1:
        v0 += _par3(C[py - 1, px], C[py, px], C[py + 1, px])

    if not np.isfinite(u0) or not np.isfinite(v0):
        u0 = v0 = 0.0

    # Dimensionless local coordinates; 16 pixels is the length unit.
    xs = (Xg - cx) / 16.0
    ys = (Yg - cy) / 16.0
    x2 = xs * xs
    xy = xs * ys
    y2 = ys * ys

    # p = [u0,u1,u2,u3,u4,u5, v0,v1,v2,v3,v4,v5]
    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    stages = (
        (1.4, 15.0, 6, 6, 1),
        (0.7, 12.5, 6, 6, 3),
        (0.0, 11.0, 12, 8, 3),
    )

    for sg, support, mode, iters, order in stages:
        a = nd.gaussian_filter(A0, sg, mode='nearest') if sg > 0 else A0
        b = nd.gaussian_filter(B0, sg, mode='nearest') if sg > 0 else B0
        ay, ax = np.gradient(a)
        w0 = np.exp(-rr / (2.0 * support * support))

        if mode == 12:
            # Ensure a valid affine starting point when switching to quadratic.
            pass

        for _ in range(iters):
            if mode == 6:
                U = p[0] + p[1] * xs + p[2] * ys
                V = p[6] + p[7] * xs + p[8] * ys
            else:
                U = p[0] + p[1] * xs + p[2] * ys + p[3] * x2 + p[4] * xy + p[5] * y2
                V = p[6] + p[7] * xs + p[8] * ys + p[9] * x2 + p[10] * xy + p[11] * y2

            yy = Yg + V
            xx = Xg + U
            Bw = nd.map_coordinates(b, [yy, xx], order=order, mode='nearest')
            byw, bxw = np.gradient(Bw)
            gx = 0.5 * (ax + bxw)
            gy = 0.5 * (ay + byw)

            r = Bw - a
            valid = (xx >= 0.0) & (xx <= n - 1) & (yy >= 0.0) & (yy <= n - 1)
            sc = np.sqrt((w0 * r * r).sum() / (w0.sum() + 1e-12)) + 1e-12
            rob = 1.0 / (1.0 + (r / (2.4 * sc)) ** 2)
            w = (w0 * valid * rob).ravel()
            rr_flat = r.ravel()

            if mode == 6:
                cols = [
                    (gx).ravel(), (gx * xs).ravel(), (gx * ys).ravel(),
                    (gy).ravel(), (gy * xs).ravel(), (gy * ys).ravel(),
                ]
            else:
                cols = [
                    gx.ravel(), (gx * xs).ravel(), (gx * ys).ravel(),
                    (gx * x2).ravel(), (gx * xy).ravel(), (gx * y2).ravel(),
                    gy.ravel(), (gy * xs).ravel(), (gy * ys).ravel(),
                    (gy * x2).ravel(), (gy * xy).ravel(), (gy * y2).ravel(),
                ]

            J = np.stack(cols, axis=1)
            H = J.T @ (J * w[:, None])
            rhs = J.T @ (w * rr_flat)
            m = H.shape[0]
            tr = np.trace(H) + 1e-12
            H += np.eye(m) * (1e-5 * tr)
            if mode == 12:
                for k in (3, 4, 5, 9, 10, 11):
                    H[k, k] += 0.01 * tr
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            if mode == 6:
                dp[0] = np.clip(dp[0], -1.0, 1.0)
                dp[3] = np.clip(dp[3], -1.0, 1.0)
                dp[1:3] = np.clip(dp[1:3], -0.8, 0.8)
                dp[4:6] = np.clip(dp[4:6], -0.8, 0.8)
                p[0:3] += dp[0:3]
                p[6:9] += dp[3:6]
            else:
                dp[0] = np.clip(dp[0], -1.0, 1.0)
                dp[6] = np.clip(dp[6], -1.0, 1.0)
                dp[1:6] = np.clip(dp[1:6], -0.8, 0.8)
                dp[7:12] = np.clip(dp[7:12], -0.8, 0.8)
                p += dp

            if abs(dp[0]) + abs(dp[6]) < 5e-4 and np.max(np.abs(dp)) < 2e-3:
                break

    # Mean over the central 10x10 pixels: var((px-63.5)/16) = 8.25/256.
    qv = 8.25 / 256.0
    uout = p[0] + (p[3] + p[5]) * qv
    vout = p[6] + (p[9] + p[11]) * qv

    if not np.isfinite(uout) or not np.isfinite(vout):
        uout, vout = u0, v0
    return float(np.clip(uout, -12.0, 12.0)), float(np.clip(vout, -12.0, 12.0))
