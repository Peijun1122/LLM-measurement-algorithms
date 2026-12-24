import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-14:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _initial(C, D):
    n = C.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    sig = 12.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sig * sig))

    a = (C - C.mean()) * w
    b = D - D.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )

    R = 8
    mid = n // 2
    S = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    iy = min(max(iy, 1), 2 * R - 1)
    ix = min(max(ix, 1), 2 * R - 1)

    u = (ix - R) + _p3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1])
    v = (iy - R) + _p3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix])
    return float(u), float(v)


def _features(x, y, nb):
    one = np.ones_like(x)
    if nb == 3:
        return np.stack([one, x, y], axis=-1)
    return np.stack([one, x, y, x * x, x * y, y * y], axis=-1)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Remove the fixed camera background and retain the 2-3 px particle band.
    RA = A - G
    RB = B - G
    RA -= np.median(RA)
    RB -= np.median(RB)

    C = nd.gaussian_filter(RA, 0.42, mode='nearest') - nd.gaussian_filter(RA, 4.8, mode='nearest')
    D = nd.gaussian_filter(RB, 0.42, mode='nearest') - nd.gaussian_filter(RB, 4.8, mode='nearest')
    C -= np.median(C)
    D -= np.median(D)

    u_init, v_init = _initial(C, D)

    # Central 96 x 96 region: enough context while staying fast and away from edges.
    n = 96
    s0 = (128 - n) // 2
    sl = slice(s0, s0 + n)
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    xf = (X - c) / 10.0
    yf = (Y - c) / 10.0

    # p = [u coefficients..., v coefficients...]
    p = np.array([u_init, 0.0, 0.0, v_init, 0.0, 0.0], dtype=float)

    # sg: smoothing, sigw: central weight sigma, nb: terms per component, iters
    levels = (
        (1.55, 13.0, 3, 5),
        (0.80, 10.0, 3, 5),
        (0.38, 8.0, 3, 5),
        (0.38, 9.0, 6, 5),
    )

    for sg, sigw, nb, iters in levels:
        if sg > 0:
            a_full = nd.gaussian_filter(C, sg, mode='nearest')
            b_full = nd.gaussian_filter(D, sg, mode='nearest')
        else:
            a_full, b_full = C, D

        a = a_full[sl, sl]
        b = b_full[sl, sl]

        if nb == 6 and len(p) == 6:
            p = np.concatenate([p[:3], np.zeros(3), p[3:], np.zeros(3)])
        elif nb == 3 and len(p) == 12:
            p = np.concatenate([p[:3], p[6:9]])

        F = _features(xf, yf, nb).reshape(-1, nb)
        w0 = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * sigw * sigw))
        ay, ax = np.gradient(a)

        for _ in range(iters):
            fu = p[:nb]
            fv = p[nb:2 * nb]
            U = (F @ fu).reshape(n, n)
            V = (F @ fv).reshape(n, n)

            yy = Y + V
            xx = X + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)

            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            ins = (yy >= 0.0) & (yy <= n - 1.0) & (xx >= 0.0) & (xx <= n - 1.0)
            wbase = w0 * ins
            den = float(wbase.sum()) + 1e-12
            sc = np.sqrt(float((wbase * r * r).sum()) / den) + 1e-9
            rob = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2)
            w = wbase * rob

            gxf = gx.ravel()
            gyf = gy.ravel()
            J = np.empty((n * n, 2 * nb), dtype=float)
            J[:, :nb] = gxf[:, None] * F
            J[:, nb:] = gyf[:, None] * F

            wf = w.ravel()
            rf = r.ravel()
            Jw = J * wf[:, None]
            H = J.T @ Jw
            rhs = -(J.T @ (wf * rf))

            tr = float(np.trace(H)) / (2.0 * nb) + 1e-12
            R = np.eye(2 * nb) * (1e-6 * tr + 1e-12)

            if nb == 6:
                # A weak prior toward zero for the quadratic terms only.
                lam = 0.02 * tr
                for k in (3, 4, 5, 9, 10, 11):
                    R[k, k] += lam
                    rhs[k] += -lam * p[k]

            try:
                dp = np.linalg.solve(H + R, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H + R, rhs, rcond=None)

            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[nb] = np.clip(dp[nb], -1.0, 1.0)
            dp[1:3] = np.clip(dp[1:3], -0.6, 0.6)
            dp[nb + 1:nb + 3] = np.clip(dp[nb + 1:nb + 3], -0.6, 0.6)
            if nb == 6:
                idx = [3, 4, 5, 9, 10, 11]
                dp[idx] = np.clip(dp[idx], -0.35, 0.35)

            p += dp
            if abs(dp[0]) + abs(dp[nb]) < 4e-4:
                break

    nb = 6
    if len(p) != 12:
        p = np.concatenate([p[:3], np.zeros(3), p[3:], np.zeros(3)])

    u0 = float(p[0])
    v0 = float(p[6])

    # Convert the Taylor model at the centre to the mean over the central 10x10.
    # Here x=(column-63.5)/10, and E[dx^2]=8.25, so E[x^2]=0.0825.
    corr_u = 0.0825 * (float(p[3]) + float(p[5]))
    corr_v = 0.0825 * (float(p[9]) + float(p[11]))
    corr_u = float(np.clip(corr_u, -1.0, 1.0))
    corr_v = float(np.clip(corr_v, -1.0, 1.0))

    u = u0 + corr_u
    v = v0 + corr_v

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 12.0 or abs(v) > 12.0:
        u, v = u_init, v_init

    return float(u), float(v)
