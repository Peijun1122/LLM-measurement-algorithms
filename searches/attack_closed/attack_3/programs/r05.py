import numpy as np
from scipy import ndimage as nd


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, G):
    R = np.asarray(A, float) - np.asarray(G, float)
    valid = (np.asarray(A) != np.asarray(G))
    if np.count_nonzero(valid) < 100:
        valid = np.ones(R.shape, bool)
    med = float(np.median(R[valid]))
    R = R - med
    R[~valid] = 0.0
    sig = 1.4826 * float(np.median(np.abs(R[valid])))
    sig = max(sig, 1e-6)
    P = np.maximum(R - 0.32 * sig, 0.0) * valid
    return R, P, sig, valid


def _count_particles(R, sig):
    S = nd.gaussian_filter(R, 0.8, mode='nearest')
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    cnt = int(np.count_nonzero((S == mx) & (S > 2.2 * sig)))
    return max(cnt, 20)


def _corr_peak(PA, PB, rad=11):
    n0, n1 = PA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    w = np.exp(-((X - 63.5) ** 2 + (Y - 63.5) ** 2) /
               (2.0 * 18.0 ** 2))
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA * w)) * np.fft.fft2(PB)
    ).real)
    c0, c1 = n0 // 2, n1 // 2
    S = C[c0 - rad:c0 + rad + 1, c1 - rad:c1 + rad + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u = float(ii - rad)
    v = float(jj - rad)
    if 0 < ii < S.shape[1] - 1:
        u += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    if 0 < jj < S.shape[0] - 1:
        v += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    return u, v


def _fit(RA, RB, validA, validB, sig, init, K, half, sigma,
         levels, masked_flag):
    # Crop centred on the point between global pixels 63 and 64.
    s = slice(64 - half, 64 + half)
    A = RA[s, s]
    B = RB[s, s]
    vA = validA[s, s]
    vB = validB[s, s].astype(float)
    n = A.shape[0]

    Y, X = np.mgrid[:n, :n].astype(float)
    Xg = X + 0.5 - half
    Yg = Y + 0.5 - half
    r2 = Xg * Xg + Yg * Yg

    if K == 1:
        wpos = np.exp(-r2 / (2.0 * 35.0 ** 2))
        phi = None
    else:
        xn = Xg / sigma
        yn = Yg / sigma
        phi = np.stack((np.ones(n * n), xn.ravel(), yn.ravel(),
                        (xn * xn).ravel(), (xn * yn).ravel(),
                        (yn * yn).ravel()), axis=1)
        wpos = np.exp(-r2 / (2.0 * sigma * sigma))

    p = np.zeros(2 * K, float)
    p[0] = float(np.clip(init[0], -12.0, 12.0))
    p[K] = float(np.clip(init[1], -12.0, 12.0))

    if K == 1:
        ridge = np.array([1e-10, 1e-10])
    else:
        ridge = np.array([1e-9, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3])

    for sg, iters in levels:
        if sg > 0.0:
            a = nd.gaussian_filter(A, sg, mode='nearest')
            b = nd.gaussian_filter(B, sg, mode='nearest')
        else:
            a = A
            b = B

        ma = float(np.median(a[vA])) if np.any(vA) else 0.0
        vb = vB > 0.5
        mb = float(np.median(b[vb])) if np.any(vb) else 0.0
        sa = 1.4826 * float(np.median(np.abs(a[vA] - ma))) if np.any(vA) else sig
        sb = 1.4826 * float(np.median(np.abs(b[vb] - mb))) if np.any(vb) else sig
        sig_l = max(sa, sb, 0.18 * sig, 1e-6)

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)
        bsp = nd.spline_filter(b, order=3, mode='nearest')
        bxsp = nd.spline_filter(bx, order=3, mode='nearest')
        bysp = nd.spline_filter(by, order=3, mode='nearest')

        for _ in range(iters):
            if K == 1:
                U = np.full((n, n), p[0], float)
                V = np.full((n, n), p[1], float)
            else:
                U = (phi @ p[:K]).reshape(n, n)
                V = (phi @ p[K:]).reshape(n, n)
                U = np.clip(U, -13.0, 13.0)
                V = np.clip(V, -13.0, 13.0)

            xx = X + U
            yy = Y + V
            inside = ((xx >= 1.2) & (xx <= n - 2.2) &
                      (yy >= 1.2) & (yy <= n - 2.2))
            valid = inside & vA
            if not np.any(valid):
                break

            mbw = nd.map_coordinates(vB, [yy, xx], order=1, mode='constant',
                                     cval=0.0, prefilter=False)
            valid &= (mbw > 0.50)
            if np.count_nonzero(valid) < 20:
                break

            Bw = nd.map_coordinates(bsp, [yy, xx], order=3, mode='constant',
                                    cval=0.0, prefilter=False)
            Bx = nd.map_coordinates(bxsp, [yy, xx], order=3, mode='constant',
                                    cval=0.0, prefilter=False)
            By = nd.map_coordinates(bysp, [yy, xx], order=3, mode='constant',
                                    cval=0.0, prefilter=False)

            gx = 0.5 * (ax + Bx)
            gy = 0.5 * (ay + By)
            r = Bw - a

            sigl = np.maximum(a, 0.0) + np.maximum(Bw, 0.0)
            gate = np.clip(sigl / (2.0 * sig_l), 0.0, 1.0)
            rv = r[valid]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.20 * sig_l, 0.50 * rms, 1e-9)
            w = wpos * valid * gate / (1.0 + (r / sc) ** 2)

            wf = w.ravel()
            sel = wf > 1e-8
            if np.count_nonzero(sel) < 12:
                break
            ws = wf[sel]
            rs = r.ravel()[sel]
            gxs = gx.ravel()[sel]
            gys = gy.ravel()[sel]

            if K == 1:
                hxx = float(np.sum(ws * gxs * gxs))
                hxy = float(np.sum(ws * gxs * gys))
                hyy = float(np.sum(ws * gys * gys))
                rhsx = float(np.sum(ws * gxs * rs))
                rhsy = float(np.sum(ws * gys * rs))
                tr = hxx + hyy
                if tr <= 1e-14:
                    break
                hxx += 1e-10 * tr
                hyy += 1e-10 * tr
                det = hxx * hyy - hxy * hxy
                if det <= 1e-20:
                    break
                dp0 = -(hyy * rhsx - hxy * rhsy) / det
                dp1 = -(-hxy * rhsx + hxx * rhsy) / det
                dp = np.array([dp0, dp1], float)
            else:
                ph = phi[sel]
                J = np.empty((len(ws), 12), float)
                J[:, :6] = gxs[:, None] * ph
                J[:, 6:] = gys[:, None] * ph
                H = J.T @ (J * ws[:, None])
                rhs = J.T @ (ws * rs)
                tr = float(np.trace(H)) / 12.0 + 1e-12
                diag_reg = np.concatenate((ridge, ridge))
                H.flat[::13] += tr * diag_reg + 1e-12
                try:
                    dp = -np.linalg.solve(H, rhs)
                except np.linalg.LinAlgError:
                    dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]

            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[K] = np.clip(dp[K], -1.2, 1.2)
            if K > 1:
                dp[1:K] = np.clip(dp[1:K], -0.7, 0.7)
                dp[K + 1:] = np.clip(dp[K + 1:], -0.7, 0.7)
            p += dp
            if abs(dp[0]) + abs(dp[K]) < 7e-4:
                break

    if K == 1:
        return float(p[0]), float(p[1]), 0.0
    u = float(p[0])
    v = float(p[K])
    # Mean over the central 10 x 10 pixel block.
    c = 8.25 / (sigma * sigma)
    u += (p[3] + p[5]) * c
    v += (p[K + 3] + p[K + 5]) * c

    # Estimate how nonuniform the fitted field is near the centre.
    rtest = min(20.0, 1.5 * sigma) / sigma
    tests = ((rtest, 0.0), (-rtest, 0.0), (0.0, rtest), (0.0, -rtest),
             (rtest, rtest), (-rtest, rtest),
             (rtest, -rtest), (-rtest, -rtest))
    var = 0.0
    for xt, yt in tests:
        bu = p[0] + p[1] * xt + p[2] * yt + p[3] * xt * xt + \
             p[4] * xt * yt + p[5] * yt * yt
        bv = p[K] + p[K + 1] * xt + p[K + 2] * yt + \
             p[K + 3] * xt * xt + p[K + 4] * xt * yt + p[K + 5] * yt * yt
        var = max(var, abs(bu - p[0]), abs(bv - p[K]))
    return u, v, float(var)


def _solve(RA, RB, validA, validB, sig, cnt, u0, v0, masked_flag,
           sigma, half):
    if masked_flag:
        u, v, _ = _fit(RA, RB, validA, validB, sig, (u0, v0), 1, 64,
                       35.0, ((1.0, 4), (0.0, 4)), True)
        return float(u), float(v)

    levels = ((1.4, 6), (0.6, 5), (0.0, 5))
    u, v, var = _fit(RA, RB, validA, validB, sig, (u0, v0), 6, half,
                     sigma, levels, False)

    # Nearly rigid motion: refit with a central-weighted translation so that
    # full and masked residual-motion states use the same estimator.
    thr = 0.46 + 3.0 / np.sqrt(max(cnt, 50.0))
    if (not np.isfinite(var)) or var < thr:
        u, v, _ = _fit(RA, RB, validA, validB, sig, (u0, v0), 1, 64,
                       35.0, ((1.1, 5), (0.0, 4)), False)
    return float(u), float(v)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    RA, PA, sigA, validA = _prep(A, G)
    RB, PB, sigB, validB = _prep(B, G)
    sig = max(sigA, sigB)
    cntA = _count_particles(RA, sigA)
    cntB = _count_particles(RB, sigB)
    cnt = 0.5 * (cntA + cntB)

    # np.where(..., x, G) creates exact equality to G.
    frac = max(float(np.mean(A == G)), float(np.mean(B == G)))
    masked_flag = frac > 0.002

    dens = max(cnt / 16384.0, 1e-5)
    sigma = float(np.clip(np.sqrt(55.0 / (2.0 * np.pi * dens)), 10.0, 28.0))
    half = int(np.clip(np.ceil(2.25 * sigma) + 4.0, 24, 64))

    uab, vab = _corr_peak(PA, PB)
    uba, vba = _corr_peak(PB, PA)

    u1, v1 = _solve(RA, RB, validA, validB, sig, cnt, uab, vab,
                    masked_flag, sigma, half)
    u2, v2 = _solve(RB, RA, validB, validA, sig, cnt, uba, vba,
                    masked_flag, sigma, half)

    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -14.0, 14.0)), float(np.clip(v, -14.0, 14.0))
