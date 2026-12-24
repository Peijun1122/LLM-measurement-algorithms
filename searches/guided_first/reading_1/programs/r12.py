import numpy as np
from scipy import ndimage as nd

_C = 63.5
_Q = 8.25 / 100.0   # E[x^2] for x=(pixel-centre)/10 over central 10x10


def _p3(l, c, r):
    d = l - 2.0 * c + r
    if not np.isfinite(d) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _prep(X, G):
    R = np.asarray(X, float) - np.asarray(G, float)
    # Suppress stationary structure and slow illumination; keep 2-3 px particles.
    return nd.gaussian_filter(R, 0.72) - nd.gaussian_filter(R, 2.85)


def _density(FA, FB):
    cnt = 0.0
    n = FA.shape[0]
    Y, X = np.mgrid[:n, :n]
    inside = ((X - _C) ** 2 + (Y - _C) ** 2) <= 45.0 * 45.0
    for F in (FA, FB):
        med = float(np.median(F))
        sig = 1.4826 * float(np.median(np.abs(F - med))) + 1e-9
        mx = nd.maximum_filter(F, size=3, mode='nearest')
        ys, xs = np.where((F == mx) & (F > med + 2.75 * sig) & inside)
        cnt += 0.5 * len(ys)
    return float(cnt * 100.0 / (np.pi * 45.0 * 45.0))


def _samp(F, Y, X):
    n0, n1 = F.shape
    Y = np.clip(Y, 0.0, n0 - 1.000001)
    X = np.clip(X, 0.0, n1 - 1.000001)
    y0 = np.floor(Y).astype(np.intp)
    x0 = np.floor(X).astype(np.intp)
    y1 = np.minimum(y0 + 1, n0 - 1)
    x1 = np.minimum(x0 + 1, n1 - 1)
    wy = Y - y0
    wx = X - x0
    return ((F[y0, x0] * (1.0 - wx) + F[y0, x1] * wx) * (1.0 - wy) +
            (F[y1, x0] * (1.0 - wx) + F[y1, x1] * wx) * wy)


def _corr_one(A, B, sigma):
    n = A.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = 0.5 * (n - 1)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * sigma * sigma))
    a = (A - float(A.mean())) * w
    b = (B - float(B.mean())) * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    mid = n // 2
    R = 10
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = min(max(int(j), 1), 2 * R - 1)
    i = min(max(int(i), 1), 2 * R - 1)
    jj, ii = mid - R + j, mid - R + i
    u = float(ii - mid)
    v = float(jj - mid)
    if 1 <= ii < n - 1:
        u += _p3(C[jj, ii - 1], C[jj, ii], C[jj, ii + 1])
    if 1 <= jj < n - 1:
        v += _p3(C[jj - 1, ii], C[jj, ii], C[jj + 1, ii])
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))


def _corr_sym(A, B, sigma):
    ab = _corr_one(A, B, sigma)
    ba = _corr_one(B, A, sigma)
    return 0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1])


def _symmetric_gn(a0, b0, sigma, u0, v0):
    n = a0.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = 0.5 * (n - 1)
    dxp = X - c
    dyp = Y - c
    xn = dxp / 10.0
    yn = dyp / 10.0
    Phi = np.stack(
        [np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn], axis=-1
    ).reshape(-1, 6)

    r2 = dxp * dxp + dyp * dyp
    p = np.zeros((2, 6), float)
    p[0, 0] = float(u0)
    p[1, 0] = float(v0)

    # Spatial narrowing: wider context first, narrow central support last.
    levels = ((1.25, 5, 1.45), (0.55, 4, 1.18), (0.0, 4, 1.0))
    for sg, iters, sfact in levels:
        if sg > 0.0:
            A = nd.gaussian_filter(a0, sg)
            B = nd.gaussian_filter(b0, sg)
        else:
            A, B = a0, b0
        ay, ax = np.gradient(A)
        by, bx = np.gradient(B)

        W0 = np.exp(-r2 / (2.0 * (sigma * sfact) ** 2)).reshape(-1)
        if float(W0.sum()) <= 1e-12:
            W0 = np.ones(n * n, float) * 1e-9

        for _ in range(iters):
            uu = (Phi @ p[0]).reshape(n, n)
            vv = (Phi @ p[1]).reshape(n, n)

            ca = Y - 0.5 * vv
            cb = Y + 0.5 * vv
            da = X - 0.5 * uu
            db = X + 0.5 * uu

            aw = _samp(A, ca, da)
            bw = _samp(B, cb, db)
            gax = _samp(ax, ca, da)
            gay = _samp(ay, ca, da)
            gbx = _samp(bx, cb, db)
            gby = _samp(by, cb, db)
            gx = 0.5 * (gax + gbx)
            gy = 0.5 * (gay + gby)
            res = bw - aw

            # Only pixels whose two half-warped samples are genuinely inside.
            mask = ((ca >= 0.0) & (ca <= n - 1.0) &
                    (da >= 0.0) & (da <= n - 1.0) &
                    (cb >= 0.0) & (cb <= n - 1.0) &
                    (db >= 0.0) & (db <= n - 1.0))
            wb = W0 * mask.reshape(-1).astype(float)
            rf = res.reshape(-1)
            sw = float(wb.sum()) + 1e-12
            rms = np.sqrt(float((wb * rf * rf).sum()) / sw) + 1e-12

            medval = float(np.median(aw))
            mad_r = 1.4826 * float(np.median(np.abs(aw - medval))) + 1e-9
            sc = max(0.55 * rms, 0.06 * mad_r, 1e-6)
            w = wb / (1.0 + (rf / (2.4 * sc)) ** 2)

            gxf = gx.reshape(-1)
            gyf = gy.reshape(-1)
            J = np.hstack([gxf[:, None] * Phi, gyf[:, None] * Phi])

            H = J.T @ (J * w[:, None])
            g = J.T @ (w * rf)
            tr = float(np.trace(H)) + 1e-12
            base = np.array([1e-6, 3e-4, 3e-4, 7e-3, 7e-3, 9e-3],
                            float) * tr
            H += np.diag(np.concatenate([base, base]) + 1e-12)
            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, g, rcond=None)[0]

            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.3, 1.3)
            dp[6] = np.clip(dp[6], -1.3, 1.3)
            for k in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11):
                dp[k] = np.clip(dp[k], -0.75, 0.75)

            p[0] += dp[:6]
            p[1] += dp[6:]
            p[0, 0] = np.clip(p[0, 0], -10.5, 10.5)
            p[1, 0] = np.clip(p[1, 0], -10.5, 10.5)
            p[:, 1:6] = np.clip(p[:, 1:6], -5.0, 5.0)

            if float(np.max(np.abs(dp))) < 4e-4:
                break

    u = float(p[0, 0] + _Q * (p[0, 3] + p[0, 4]))
    v = float(p[1, 0] + _Q * (p[1, 3] + p[1, 4]))
    return u, v


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    FA = _prep(A, G)
    FB = _prep(B, G)

    dens = _density(FA, FB)
    dens_c = float(np.clip(dens, 0.7, 14.0))
    sigma = float(np.clip(16.0 / np.sqrt(dens_c), 8.0, 18.0))

    # Common 64 x 64 crop, exactly centred between global pixels 63 and 64.
    k = 32
    a = FA[k:128 - k, k:128 - k]
    b = FB[k:128 - k, k:128 - k]

    # Normalise only for the global correlation initialisation.
    sa = np.sqrt(float(np.mean(a * a))) + 1e-9
    sb = np.sqrt(float(np.mean(b * b))) + 1e-9
    an, bn = a / sa, b / sb

    u0, v0 = _corr_sym(an, bn, max(11.0, 1.15 * sigma))

    u, v = _symmetric_gn(a, b, sigma, u0, v0)
    if not np.isfinite(u) or not np.isfinite(v):
        u, v = u0, v0

    # A second run from a wider central correlation, retained only if finite.
    # Its symmetric GN result is averaged with the first to reduce branch jitter.
    u0b, v0b = _corr_sym(an, bn, 23.0)
    if abs(u0b - u0) + abs(v0b - v0) > 0.7:
        u2, v2 = _symmetric_gn(a, b, min(22.0, sigma * 1.35), u0b, v0b)
        if (np.isfinite(u2) and np.isfinite(v2) and
                np.hypot(u2 - u, v2 - v) < 3.0):
            u = 0.72 * u + 0.28 * u2
            v = 0.72 * v + 0.28 * v2

    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))
