import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _preprocess(I, G):
    D = np.asarray(I, dtype=np.float64) - np.asarray(G, dtype=np.float64)
    hi = nd.gaussian_filter(D, 0.75)
    lo = nd.gaussian_filter(D, 2.8)
    P = hi - lo
    med = np.median(P)
    sig = 1.4826 * np.median(np.abs(P - med)) + 1e-12
    P = np.maximum(P - med - 0.75 * sig, 0.0)
    return P


def _init_shift(A, B):
    n = A.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((xx - 63.5) ** 2 + (yy - 63.5) ** 2) / (2.0 * 16.5 ** 2))
    ws = w.sum() + 1e-12
    ma = (A * w).sum() / ws
    mb = (B * w).sum() / ws
    aw = (A - ma) * w
    bw = (B - mb) * w
    C = np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real

    R = 10
    best = -1e300
    bi = bj = 0
    for dy in range(-R, R + 1):
        iy = dy % n
        for dx in range(-R, R + 1):
            val = C[iy, dx % n]
            if val > best:
                best = val
                bi, bj = dy, dx
    iy = bi % n
    ix = bj % n
    ox = _p3(C[iy, (bj - 1) % n], C[iy, ix], C[iy, (bj + 1) % n])
    oy = _p3(C[(bi - 1) % n, ix], C[iy, ix], C[(bi + 1) % n, ix])
    return float(bj + ox), float(bi + oy)


def _residual_shift(A, Bw, X, Y):
    n = A.shape[0]
    w = np.exp(-((X - 63.5) ** 2 + (Y - 63.5) ** 2) / (2.0 * 16.5 ** 2))
    ws = w.sum() + 1e-12
    ma = (A * w).sum() / ws
    mb = (Bw * w).sum() / ws
    aw = (A - ma) * w
    bw = (Bw - mb) * w
    C = np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real

    R = min(5, n // 12)
    best = -1e300
    bi = bj = 0
    for dy in range(-R, R + 1):
        iy = dy % n
        for dx in range(-R, R + 1):
            val = C[iy, dx % n]
            if val > best:
                best = val
                bi, bj = dy, dx
    iy = bi % n
    ix = bj % n
    ox = _p3(C[iy, (bj - 1) % n], C[iy, ix], C[iy, (bj + 1) % n])
    oy = _p3(C[(bi - 1) % n, ix], C[iy, ix], C[(bi + 1) % n, ix])
    return float(bj + ox), float(bi + oy)


def estimate(A, B, G):
    A = _preprocess(A, G)
    B = _preprocess(B, G)
    n = A.shape[0]

    u0, v0 = _init_shift(A, B)

    k0, k1 = 24, 104
    Y, X = np.mgrid[k0:k1, k0:k1].astype(float)
    xn = (X - 63.5) / 24.0
    yn = (Y - 63.5) / 24.0
    one = np.ones_like(xn)
    bas_all = np.stack([one, xn, yn, xn * xn, xn * yn, yn * yn], axis=-1)

    pu = np.array([u0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    pv = np.array([v0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

    stages = (
        (1.8, 3, 18.0, 4),
        (0.8, 6, 15.5, 4),
        (0.25, 6, 14.0, 3),
        (0.0, 6, 14.0, 2),
    )

    for sg, mpar, wsig, niter in stages:
        a = nd.gaussian_filter(A, sg) if sg > 0 else A
        b = nd.gaussian_filter(B, sg) if sg > 0 else B

        ay_full, ax_full = np.gradient(a)
        axr = ax_full[k0:k1, k0:k1]
        ayr = ay_full[k0:k1, k0:k1]
        ar = a[k0:k1, k0:k1]
        byb, bxb = np.gradient(b)

        Bf = bas_all[..., :mpar].reshape(-1, mpar)
        w0_2d = np.exp(-((X - 63.5) ** 2 + (Y - 63.5) ** 2) / (2.0 * wsig ** 2))

        for _ in range(niter):
            Bs = bas_all[..., :mpar]
            U = np.tensordot(Bs, pu[:mpar], axes=([-1], [0]))
            V = np.tensordot(Bs, pv[:mpar], axes=([-1], [0]))
            yy = Y + V
            xx = X + U

            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            bx = nd.map_coordinates(bxb, [yy, xx], order=1, mode='nearest')
            by = nd.map_coordinates(byb, [yy, xx], order=1, mode='nearest')

            gx = 0.5 * (axr + bx)
            gy = 0.5 * (ayr + by)
            r = bw - ar

            ins = (yy >= 0) & (yy <= n - 1) & (xx >= 0) & (xx <= n - 1)
            wsum = (w0_2d * ins).sum() + 1e-12
            sc = np.sqrt((w0_2d * ins * r * r).sum() / wsum) + 1e-9
            wgt = w0_2d * ins / (1.0 + (r / (2.2 * sc)) ** 2)

            J = np.concatenate(
                [(gx.ravel()[:, None]) * Bf, (gy.ravel()[:, None]) * Bf], axis=1
            )
            wv = wgt.ravel()
            H = J.T @ (J * wv[:, None])
            rhs = J.T @ (wv * r.ravel())

            tr = np.trace(H)
            if (not np.isfinite(tr)) or tr <= 1e-18:
                break
            H = H + np.eye(2 * mpar) * (3e-5 * tr / (2.0 * mpar) + 1e-12)

            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            for j in range(dp.size):
                lim = 0.9 if j in (0, mpar) else 0.7
                if dp[j] > lim:
                    dp[j] = lim
                elif dp[j] < -lim:
                    dp[j] = -lim

            pu[:mpar] += dp[:mpar]
            pv[:mpar] += dp[mpar:]
            if np.max(np.abs(dp)) < 1e-3:
                break

    # Warp B by the fitted field over the central 64x64 and estimate residual shift.
    c0, c1 = 32, 96
    Yc, Xc = np.mgrid[c0:c1, c0:c1].astype(float)
    xc = (Xc - 63.5) / 24.0
    yc = (Yc - 63.5) / 24.0
    oc = np.ones_like(xc)
    Bc = np.stack([oc, xc, yc, xc * xc, xc * yc, yc * yc], axis=-1)
    Uc = np.tensordot(Bc, pu, axes=([-1], [0]))
    Vc = np.tensordot(Bc, pv, axes=([-1], [0]))
    Bw = nd.map_coordinates(B, [Yc + Vc, Xc + Uc], order=3, mode='nearest')
    Ac = A[c0:c1, c0:c1]
    ex, ey = _residual_shift(Ac, Bw, Xc, Yc)

    # Mean of the fitted displacement over the central 10x10 pixels.
    idx = np.arange(59, 69, dtype=float)
    Yf, Xf = np.meshgrid(idx, idx, indexing='ij')
    xf = (Xf - 63.5) / 24.0
    yf = (Yf - 63.5) / 24.0
    of = np.ones_like(xf)
    Bf = np.stack([of, xf, yf, xf * xf, xf * yf, yf * yf], axis=-1)
    u_mean = float(np.mean(np.tensordot(Bf, pu, axes=([-1], [0]))))
    v_mean = float(np.mean(np.tensordot(Bf, pv, axes=([-1], [0]))))

    return u_mean + ex, v_mean + ey
