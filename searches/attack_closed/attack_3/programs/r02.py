import numpy as np
from scipy import ndimage as nd


def _coarse(PA, PB, sigma=22.0, rad=10):
    n0, n1 = PA.shape
    y, x = np.mgrid[:n0, :n1].astype(float)
    cx, cy = (n1 - 1) * 0.5, (n0 - 1) * 0.5
    w = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma * sigma))
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA * w)) * np.fft.fft2(PB * w)
    ).real)
    c0, c1 = n0 // 2, n1 // 2
    S = C[c0 - rad:c0 + rad + 1, c1 - rad:c1 + rad + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u, v = float(ii - rad), float(jj - rad)
    if 0 < ii < S.shape[1] - 1:
        l, m, r = S[jj, ii - 1], S[jj, ii], S[jj, ii + 1]
        d = l - 2.0 * m + r
        if d < -1e-12:
            u += float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < jj < S.shape[0] - 1:
        l, m, r = S[jj - 1, ii], S[jj, ii], S[jj + 1, ii]
        d = l - 2.0 * m + r
        if d < -1e-12:
            v += float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    return u, v


def _basis(K, Xn, Yn):
    if K == 1:
        return np.ones((Xn.size, 1), float)
    if K == 3:
        return np.stack((np.ones(Xn.size), Xn.ravel(), Yn.ravel()), axis=1)
    x = Xn.ravel()
    y = Yn.ravel()
    return np.stack((np.ones(x.size), x, y, x * x, x * y, y * y), axis=1)


def _fit(RA, RB, p, K, sigma, iters, order, gax, gay, noise,
         masked, maskA, maskB):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    Xn = (X - 63.5) / 20.0
    Yn = (Y - 63.5) / 20.0
    phi = _basis(K, Xn, Yn)
    w0 = np.exp(-((X - 63.5) ** 2 + (Y - 63.5) ** 2) / (2.0 * sigma * sigma))

    for it in range(iters):
        cu = p[:K]
        cv = p[K:]
        U = (phi @ cu).reshape(n0, n1)
        V = (phi @ cv).reshape(n0, n1)
        U = np.clip(U, -18.0, 18.0)
        V = np.clip(V, -18.0, 18.0)

        yy = Y + V
        xx = X + U
        RBw = nd.map_coordinates(RB, [yy, xx], order=order, mode='constant',
                                 cval=0.0, prefilter=(order > 1))
        valid = (xx >= 0.0) & (xx <= n1 - 1) & (yy >= 0.0) & (yy <= n0 - 1)
        if masked:
            mbw = nd.map_coordinates(maskB.astype(float), [yy, xx], order=1,
                                     mode='constant', cval=0.0, prefilter=False)
            valid &= maskA & (mbw > 0.95)
        if not np.any(valid):
            break

        gbx, gby = np.gradient(RBw)
        gx = 0.5 * (gax + gbx)
        gy = 0.5 * (gay + gby)
        r = RBw - RA

        rv = r[valid]
        rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
        sc = max(1.5 * noise, 0.55 * rms, 1e-9)
        wr = 1.0 / (1.0 + (r / sc) ** 2)
        w = w0 * wr * valid

        flat = valid.ravel()
        wv = w.ravel()[flat]
        rvv = r.ravel()[flat]
        gxv = gx.ravel()[flat]
        gyv = gy.ravel()[flat]
        phiv = phi[flat]

        J = np.empty((phiv.shape[0], 2 * K), float)
        J[:, :K] = gxv[:, None] * phiv
        J[:, K:] = gyv[:, None] * phiv

        H = J.T @ (J * wv[:, None])
        rhs = J.T @ (wv * rvv)

        base = (np.trace(H) / (2.0 * K)) + 1e-12
        reg = np.zeros(2 * K, float)
        if K == 1:
            reg[:] = 1e-10
        elif K == 3:
            reg[[0, 3]] = 1e-10
            reg[[1, 2, 4, 5]] = 2e-4
        else:
            reg[[0, 6]] = 1e-10
            reg[[1, 2, 7, 8]] = 5e-4
            reg[[3, 4, 5, 9, 10, 11]] = 2e-3
        H.flat[::2 * K + 1] += base * reg + 1e-12

        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
        if not np.all(np.isfinite(dp)):
            break

        dp[:K] = np.clip(dp[:K], -1.0, 1.0)
        dp[K:] = np.clip(dp[K:], -1.0, 1.0)
        if K > 1:
            dp[1:K] = np.clip(dp[1:K], -0.5, 0.5)
            dp[K + 1:] = np.clip(dp[K + 1:], -0.5, 0.5)
        p = p + dp
        if abs(dp[0]) + abs(dp[K]) < 2e-3:
            break
    return p


def _one(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    RA = A - G
    RB = B - G

    # The masked judge states set many pixels exactly to G.
    frac = max(float(np.mean(A == G)), float(np.mean(B == G)))
    masked = frac > 0.01
    maskA = (A != G) if masked else np.ones(A.shape, bool)
    maskB = (B != G) if masked else np.ones(B.shape, bool)

    ma = float(np.median(RA))
    mb = float(np.median(RB))
    sa = max(1.4826 * float(np.median(np.abs(RA - ma))), 1e-6)
    sb = max(1.4826 * float(np.median(np.abs(RB - mb))), 1e-6)
    noise = max(sa, sb)

    PA = np.maximum(RA - ma - 0.35 * sa, 0.0)
    PB = np.maximum(RB - mb - 0.35 * sb, 0.0)

    if masked:
        u0, v0 = _coarse(PA, PB, sigma=60.0, rad=10)
        p = np.array([u0, v0], float)
        p = _fit(RA, RB, p, 1, 100.0, 5, 3, np.gradient(RA, axis=1),
                 np.gradient(RA, axis=0), noise, True, maskA, maskB)
        return float(p[0]), float(p[1])

    u0, v0 = _coarse(PA, PB, sigma=22.0, rad=10)
    gax = np.gradient(RA, axis=1)
    gay = np.gradient(RA, axis=0)

    # Affine pre-fit around the centre.
    p1 = np.zeros(6, float)
    p1[0] = u0
    p1[3] = v0
    p1 = _fit(RA, RB, p1, 3, 24.0, 4, 1, gax, gay, noise,
              False, maskA, maskB)

    # Quadratic local flow model; the intercept is the centre displacement.
    p2 = np.zeros(12, float)
    p2[0] = p1[0]
    p2[1:3] = p1[1:3]
    p2[6] = p1[3]
    p2[7:9] = p1[4:6]
    p2 = _fit(RA, RB, p2, 6, 18.0, 4, 3, gax, gay, noise,
              False, maskA, maskB)

    # If the fitted field is essentially uniform, use a wide constant fit:
    # it greatly reduces variance and matches uniform residual/masked states.
    def pred(p, xv, yv):
        b = np.array([1.0, xv, yv, xv * xv, xv * yv, yv * yv])
        return float(b @ p[:6]), float(b @ p[6:])

    uc, vc = pred(p2, 0.0, 0.0)
    var = 0.0
    for xv, yv in ((-0.75, 0.0), (0.75, 0.0), (0.0, -0.75), (0.0, 0.75)):
        uu, vv = pred(p2, xv, yv)
        var = max(var, abs(uu - uc), abs(vv - vc))

    if not (np.all(np.isfinite(p2)) and var < 0.35):
        if np.all(np.isfinite(p2)):
            return float(uc), float(vc)
        return u0, v0

    pc = np.array([uc, vc], float)
    pc = _fit(RA, RB, pc, 1, 65.0, 4, 3, gax, gay, noise,
              False, maskA, maskB)
    return float(pc[0]), float(pc[1])


def estimate(A, B, G):
    u1, v1 = _one(A, B, G)
    u2, v2 = _one(B, A, G)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -16.0, 16.0)), float(np.clip(v, -16.0, 16.0))
