import numpy as np
from scipy import ndimage as nd

_C = 63.5


def _p3(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _prep(X, G):
    R = np.asarray(X, float) - np.asarray(G, float)
    # Wide-band background/illumination removal; keeps 2-3 px particles.
    return nd.gaussian_filter(R, 0.80) - nd.gaussian_filter(R, 8.0)


def _density(IA, IB):
    n = IA.shape[0]
    Y, X = np.mgrid[:n, :n]
    r2 = (X - (n - 1) * 0.5) ** 2 + (Y - (n - 1) * 0.5) ** 2
    inside = r2 <= 45.0 * 45.0
    cnt = 0.0
    for I in (IA, IB):
        med = float(np.median(I))
        mad = 1.4826 * float(np.median(np.abs(I - med))) + 1e-9
        mx = nd.maximum_filter(I, size=3, mode='nearest')
        ys, xs = np.where((I == mx) & (I > med + 2.9 * mad) & inside)
        cnt += float(len(ys))
    cnt *= 0.5
    return cnt * 100.0 / (np.pi * 45.0 * 45.0)


def _pc_init(a, b, sigma):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - (n - 1) * 0.5) ** 2 +
                 (Y - (n - 1) * 0.5) ** 2) / (2.0 * sigma * sigma))
    aa = (a - float(np.mean(a))) * w
    bb = (b - float(np.mean(b))) * w
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    mid = n // 2
    R = 10
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    rr, cc = mid - R + j, mid - R + i
    u = float(cc - mid)
    v = float(rr - mid)
    if 0 < cc < n - 1:
        u += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 0 < rr < n - 1:
        v += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    IA = _prep(A, G)
    IB = _prep(B, G)

    dens = _density(IA, IB)
    dens = float(np.clip(dens, 0.6, 12.0))
    sigma = float(np.clip(23.0 / np.sqrt(dens), 8.5, 27.0))

    # Common central crop (96 x 96); global centre 63.5 maps to local 47.5.
    k = 16
    a0 = IA[k:128 - k, k:128 - k]
    b0 = IB[k:128 - k, k:128 - k]
    a0 = a0 - float(np.mean(a0))
    b0 = b0 - float(np.mean(b0))
    a0 = a0 / (np.sqrt(float(np.mean(a0 * a0))) + 1e-9)
    b0 = b0 / (np.sqrt(float(np.mean(b0 * b0))) + 1e-9)

    # Symmetric global initialisation.
    ab = _pc_init(a0, b0, sigma)
    ba = _pc_init(b0, a0, sigma)
    u0 = 0.5 * (ab[0] - ba[0])
    v0 = 0.5 * (ab[1] - ba[1])

    n = a0.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    cx = 0.5 * (n - 1)
    cy = 0.5 * (n - 1)
    x = (X - cx) / 20.0
    y = (Y - cy) / 20.0

    # Basis: 1, x, y, x^2, y^2, xy.
    Phi = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y],
                   axis=-1).reshape(-1, 6)
    W0 = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) /
                (2.0 * sigma * sigma))
    W0 = W0.reshape(-1)

    p = np.zeros((2, 6), float)
    p[0, 0] = u0
    p[1, 0] = v0

    levels = ((1.50, 5), (0.75, 5), (0.0, 4))
    for sg, its in levels:
        if sg > 0.0:
            a = nd.gaussian_filter(a0, sg)
            b = nd.gaussian_filter(b0, sg)
        else:
            a = a0
            b = b0
        for _ in range(its):
            uu = (Phi @ p[0]).reshape(n, n)
            vv = (Phi @ p[1]).reshape(n, n)

            ya = Y - 0.5 * vv
            xa = X - 0.5 * uu
            yb = Y + 0.5 * vv
            xb = X + 0.5 * uu

            aw = nd.map_coordinates(a, [ya, xa], order=3, mode='nearest')
            bw = nd.map_coordinates(b, [yb, xb], order=3, mode='nearest')
            ayy, axx = np.gradient(aw)
            byy, bxx = np.gradient(bw)

            gx = 0.5 * (axx + bxx)
            gy = 0.5 * (ayy + byy)
            r = bw - aw

            mask = ((xa >= 0.0) & (xa <= n - 1.0) &
                    (ya >= 0.0) & (ya <= n - 1.0) &
                    (xb >= 0.0) & (xb <= n - 1.0) &
                    (yb >= 0.0) & (yb <= n - 1.0)).reshape(-1)
            rf = r.reshape(-1)
            wb = W0 * mask.astype(float)
            sw = float(wb.sum()) + 1e-12
            sc = np.sqrt(float((wb * rf * rf).sum()) / sw) + 1e-9
            sc = max(sc, 0.06)
            w = wb / (1.0 + (rf / (2.3 * sc)) ** 2)

            gxf = gx.reshape(-1)
            gyf = gy.reshape(-1)
            Jx = gxf[:, None] * Phi
            Jy = gyf[:, None] * Phi
            J = np.hstack([Jx, Jy])

            H = J.T @ (J * w[:, None])
            g = J.T @ (w * rf)
            tr = float(np.trace(H)) + 1e-12
            base = np.array([1e-5, 1e-3, 1e-3, 0.020, 0.020, 0.020],
                            float) * tr
            H += np.diag(np.concatenate([base, base]) + 1e-12)

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, g, rcond=None)[0]

            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[6] = np.clip(dp[6], -1.2, 1.2)
            for idx in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11):
                dp[idx] = np.clip(dp[idx], -0.6, 0.6)
            p[0] += dp[:6]
            p[1] += dp[6:]
            if float(np.max(np.abs(dp))) < 4e-4:
                break

    # Mean over the central 10 x 10 pixels: E[x^2]=E[y^2]=8.25/20^2.
    q = 8.25 / 400.0
    u = float(p[0, 0] + q * (p[0, 3] + p[0, 4]))
    v = float(p[1, 0] + q * (p[1, 3] + p[1, 4]))

    if not np.isfinite(u) or not np.isfinite(v):
        u, v = u0, v0
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))
