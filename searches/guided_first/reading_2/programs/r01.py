import numpy as np
from scipy import ndimage as nd


def _parabola(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial_shift(a, b):
    n = a.shape[0]
    y, x = np.mgrid[:n, :n].astype(float)
    c = (n - 1) * 0.5
    w = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2.0 * 14.0 ** 2))
    fa = np.fft.fft2(a * w)
    fb = np.fft.fft2(b * w)
    corr = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)
    R = min(9, n // 2 - 2)
    cc = n // 2
    sub = corr[cc - R:cc + R + 1, cc - R:cc + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    jj = int(np.clip(j, 1, 2 * R - 1))
    ii = int(np.clip(i, 1, 2 * R - 1))
    du = (jj - R) + _parabola(sub[ii, jj - 1], sub[ii, jj], sub[ii, jj + 1])
    dv = (ii - R) + _parabola(sub[ii - 1, jj], sub[ii, jj], sub[ii + 1, jj])
    return float(du), float(dv)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Work on a central 64 x 64 window: wide enough for context, cheap enough for map_coordinates.
    n = 64
    k = (A.shape[0] - n) // 2
    sl = slice(k, k + n)
    a0 = A[sl, sl] - G[sl, sl]
    b0 = B[sl, sl] - G[sl, sl]

    # Remove residual global offsets independently, robust to sparse bright particles.
    a0 = a0 - np.median(a0)
    b0 = b0 - np.median(b0)

    # Optional noise suppression at the coarsest scale is applied inside the loop.
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) * 0.5
    dx = X - c
    dy = Y - c
    xs = dx / 10.0
    ys = dy / 10.0
    r2 = dx * dx + dy * dy

    u0, v0 = _initial_shift(a0, b0)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)

    # Coarse-to-fine symmetric registration.  In the final passes the weights favour
    # the local neighbourhood of the measurement point while retaining enough context
    # to resolve the aperture problem at low particle density.
    stages = (
        (2.0, 6, 8.0),
        (1.1, 6, 7.5),
        (0.55, 7, 7.0),
    )

    for sigma, iterations, sigma_w in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(a0, sigma, mode='nearest')
            b = nd.gaussian_filter(b0, sigma, mode='nearest')
        else:
            a = a0
            b = b0

        # Spatial weighting around the centre; symmetric square support is implicit
        # in the affine model at the centre.
        w0 = np.exp(-r2 / (2.0 * sigma_w * sigma_w))

        for _ in range(iterations):
            U = p[0] + p[1] * xs + p[2] * ys
            V = p[3] + p[4] * xs + p[5] * ys

            # Symmetric midpoint evaluation: A at x - d/2, B at x + d/2.
            ya = Y - 0.5 * V
            xa = X - 0.5 * U
            yb = Y + 0.5 * V
            xb = X + 0.5 * U

            aw = nd.map_coordinates(a, [ya, xa], order=3, mode='nearest')
            bw = nd.map_coordinates(b, [yb, xb], order=3, mode='nearest')

            res = bw - aw

            inside = (
                (ya >= 0.0) & (ya <= n - 1.0) &
                (xa >= 0.0) & (xa <= n - 1.0) &
                (yb >= 0.0) & (yb <= n - 1.0) &
                (xb >= 0.0) & (xb <= n - 1.0)
            )

            # Gradients of the midpoint-interpolated images; their average is the
            # symmetric derivative with respect to displacement.
            ay, ax = np.gradient(aw)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)

            wsum = w0.sum() + 1e-12
            sc = np.sqrt((w0 * res * res).sum() / wsum) + 1e-9
            # Cauchy robust weights suppress unmatched particles, entering/leaving
            # tracers, and residual camera-side structure.
            w = w0 * inside / (1.0 + (res / (2.2 * sc)) ** 2)

            J = np.empty((n * n, 6), dtype=float)
            wf = w.ravel()
            rr = res.ravel()
            gxr = gx.ravel()
            gyr = gy.ravel()
            xr = xs.ravel()
            yr = ys.ravel()

            J[:, 0] = gxr
            J[:, 1] = gxr * xr
            J[:, 2] = gxr * yr
            J[:, 3] = gyr
            J[:, 4] = gyr * xr
            J[:, 5] = gyr * yr

            # Weighted normal equations.
            Jw = J * wf[:, None]
            H = J.T @ Jw
            g = Jw.T @ rr
            tr = np.trace(H)
            H += np.eye(6) * (1e-5 * tr + 1e-12)

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, g, rcond=None)[0]

            # Trust-region-style limits keep the iterative fit stable in shear/vortex cases.
            dp[0] = np.clip(dp[0], -1.5, 1.5)
            dp[3] = np.clip(dp[3], -1.5, 1.5)
            dp[1] = np.clip(dp[1], -0.6, 0.6)
            dp[2] = np.clip(dp[2], -0.6, 0.6)
            dp[4] = np.clip(dp[4], -0.6, 0.6)
            dp[5] = np.clip(dp[5], -0.6, 0.6)

            p += dp
            if abs(dp[0]) + abs(dp[3]) < 2e-3 and stage_is_fine(sigma):
                # Continue only for meaningful updates; tiny updates are harmless but skipped.
                pass

    return float(p[0]), float(p[3])


def stage_is_fine(sigma):
    return sigma <= 0.55
