import numpy as np
from scipy import ndimage as nd


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(R):
    R = np.asarray(R, float)
    med = float(np.median(R))
    R = R - med
    sig = 1.4826 * float(np.median(np.abs(R)))
    return R, max(sig, 1e-6)


def _coarse(RA, RB, sig, sigma, rad, crop=None):
    if crop is not None:
        a, b = RA[crop, crop], RB[crop, crop]
    else:
        a, b = RA, RB
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) * 0.5
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) /
               (2.0 * sigma * sigma))
    PA = np.maximum(a - 0.30 * sig, 0.0) * w
    PB = np.maximum(b - 0.30 * sig, 0.0)
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)
    ).real)
    c0, c1 = n // 2, n // 2
    S = C[c0 - rad:c0 + rad + 1, c1 - rad:c1 + rad + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u = float(ii - rad)
    v = float(jj - rad)
    if 0 < ii < S.shape[1] - 1:
        u += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    if 0 < jj < S.shape[0] - 1:
        v += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    return u, v


def _local_fit(RA, RB, sig, u0, v0):
    # 56 x 56 window centred on the point between global pixels 63 and 64.
    c0, sz = 36, 56
    A = RA[c0:c0 + sz, c0:c0 + sz]
    B = RB[c0:c0 + sz, c0:c0 + sz]
    Y, X = np.mgrid[:sz, :sz].astype(float)
    xc = (X - 27.5) / 10.0
    yc = (Y - 27.5) / 10.0
    wpos = np.exp(-((X - 27.5) ** 2 + (Y - 27.5) ** 2) /
                  (2.0 * 9.2 * 9.2))

    p = np.array([float(np.clip(u0, -14.0, 14.0)), 0.0, 0.0,
                  float(np.clip(v0, -14.0, 14.0)), 0.0, 0.0], float)

    for sg, iters in ((1.25, 5), (0.55, 5), (0.0, 4)):
        if sg > 0.0:
            a = nd.gaussian_filter(A, sg, mode='nearest')
            b = nd.gaussian_filter(B, sg, mode='nearest')
        else:
            a, b = A, B

        ma = float(np.median(a))
        mb = float(np.median(b))
        sa = 1.4826 * float(np.median(np.abs(a - ma)))
        sb = 1.4826 * float(np.median(np.abs(b - mb)))
        sl = max(sa, sb, 0.15 * sig, 1e-6)

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)
        bsp = nd.spline_filter(b, order=3, mode='nearest')
        bxsp = nd.spline_filter(bx, order=3, mode='nearest')
        bysp = nd.spline_filter(by, order=3, mode='nearest')

        for _ in range(iters):
            U = np.clip(p[0] + p[1] * xc + p[2] * yc, -15.0, 15.0)
            V = np.clip(p[3] + p[4] * xc + p[5] * yc, -15.0, 15.0)
            xx, yy = X + U, Y + V
            valid = ((xx >= 1.2) & (xx <= sz - 2.2) &
                     (yy >= 1.2) & (yy <= sz - 2.2))
            if np.count_nonzero(valid) < 30:
                break

            Bw = nd.map_coordinates(bsp, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=False)
            Bx = nd.map_coordinates(bxsp, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=False)
            By = nd.map_coordinates(bysp, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=False)
            gx = 0.5 * (ax + Bx)
            gy = 0.5 * (ay + By)
            r = Bw - a

            # Matched-signal gate: one-sided particles do not vote.
            pa = np.maximum(a, 0.0)
            pb = np.maximum(Bw, 0.0)
            gate = np.clip(np.sqrt(pa * pb) / (1.25 * sl), 0.0, 1.0)

            rv = r[valid & (gate > 0.05)]
            if rv.size < 12:
                break
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.10 * sl, 0.50 * rms, 1e-9)
            w = wpos * valid * gate / (1.0 + (r / sc) ** 2)

            cols = (gx, gx * xc, gx * yc, gy, gy * xc, gy * yc)
            H = np.empty((6, 6), float)
            rhs = np.empty(6, float)
            for i in range(6):
                ci = cols[i]
                rhs[i] = float(np.sum(w * ci * r))
                for j in range(i, 6):
                    z = float(np.sum(w * ci * cols[j]))
                    H[i, j] = z
                    H[j, i] = z
            tr = float(np.trace(H)) / 6.0 + 1e-12
            H[0, 0] += tr * 1e-8
            H[3, 3] += tr * 1e-8
            for k in (1, 2, 4, 5):
                H[k, k] += tr * 2.5e-3
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -0.8, 0.8)
            dp[3] = np.clip(dp[3], -0.8, 0.8)
            dp[1] = np.clip(dp[1], -0.4, 0.4)
            dp[2] = np.clip(dp[2], -0.4, 0.4)
            dp[4] = np.clip(dp[4], -0.4, 0.4)
            dp[5] = np.clip(dp[5], -0.4, 0.4)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 7e-4:
                break

    if not (np.isfinite(p[0]) and np.isfinite(p[3])):
        p[:] = 0.0
        p[0], p[3] = u0, v0
    # Change of the affine field over roughly +-12 pixels around the centre.
    var = 1.2 * max(abs(p[1]), abs(p[2]), abs(p[4]), abs(p[5]))
    return float(p[0]), float(p[3]), float(var), p


def _global_fit(RA, RB, sig, u0, v0):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    p = np.array([float(np.clip(u0, -15.0, 15.0)),
                  float(np.clip(v0, -15.0, 15.0))], float)

    for sg, iters in ((1.0, 4), (0.0, 4)):
        if sg > 0.0:
            a = nd.gaussian_filter(RA, sg, mode='nearest')
            b = nd.gaussian_filter(RB, sg, mode='nearest')
        else:
            a, b = RA, RB

        ma = float(np.median(a))
        mb = float(np.median(b))
        sa = 1.4826 * float(np.median(np.abs(a - ma)))
        sb = 1.4826 * float(np.median(np.abs(b - mb)))
        sl = max(sa, sb, 0.15 * sig, 1e-6)

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)
        bsp = nd.spline_filter(b, order=3, mode='nearest')
        bxsp = nd.spline_filter(bx, order=3, mode='nearest')
        bysp = nd.spline_filter(by, order=3, mode='nearest')

        for _ in range(iters):
            xx = X + p[0]
            yy = Y + p[1]
            valid = ((xx >= 1.3) & (xx <= n1 - 2.3) &
                     (yy >= 1.3) & (yy <= n0 - 2.3))
            if np.count_nonzero(valid) < 100:
                break

            Bw = nd.map_coordinates(bsp, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=False)
            Bx = nd.map_coordinates(bxsp, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=False)
            By = nd.map_coordinates(bysp, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=False)
            gx = 0.5 * (ax + Bx)
            gy = 0.5 * (ay + By)
            r = Bw - a

            pa = np.maximum(a, 0.0)
            pb = np.maximum(Bw, 0.0)
            gate = np.clip(np.sqrt(pa * pb) / (1.25 * sl), 0.0, 1.0)
            use = valid & (gate > 0.05)
            if np.count_nonzero(use) < 60:
                break
            rv = r[use]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.10 * sl, 0.50 * rms, 1e-9)
            w = valid * gate / (1.0 + (r / sc) ** 2)

            hxx = float(np.sum(w * gx * gx))
            hxy = float(np.sum(w * gx * gy))
            hyy = float(np.sum(w * gy * gy))
            rx = float(np.sum(w * gx * r))
            ry = float(np.sum(w * gy * r))
            tr = hxx + hyy
            if tr <= 1e-14:
                break
            hxx += 1e-10 * tr
            hyy += 1e-10 * tr
            det = hxx * hyy - hxy * hxy
            if det <= 1e-20:
                break
            du = -(hyy * rx - hxy * ry) / det
            dv = -(-hxy * rx + hxx * ry) / det
            if not (np.isfinite(du) and np.isfinite(dv)):
                break
            du = float(np.clip(du, -0.8, 0.8))
            dv = float(np.clip(dv, -0.8, 0.8))
            p[0] += du
            p[1] += dv
            if abs(du) + abs(dv) < 7e-4:
                break

    if not (np.isfinite(p[0]) and np.isfinite(p[1])):
        p[0], p[1] = u0, v0
    return float(p[0]), float(p[1])


def _one_dir(RA, RB, sig):
    u0, v0 = _coarse(RA, RB, sig, 12.0, 12, crop=slice(36, 92))
    lu, lv, var, _ = _local_fit(RA, RB, sig, u0, v0)
    gu0, gv0 = _coarse(RA, RB, sig, 42.0, 12)
    gu, gv = _global_fit(RA, RB, sig, gu0, gv0)
    return lu, lv, var, gu, gv


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    RA, sigA = _prep(A - G)
    RB, sigB = _prep(B - G)
    sig = max(sigA, sigB)

    l1u, l1v, var1, g1u, g1v = _one_dir(RA, RB, sig)
    l2u, l2v, var2, g2u, g2v = _one_dir(RB, RA, sig)

    lu = 0.5 * (l1u - l2u)
    lv = 0.5 * (l1v - l2v)
    gu = 0.5 * (g1u - g2u)
    gv = 0.5 * (g1v - g2v)
    if not (np.isfinite(lu) and np.isfinite(lv) and
            np.isfinite(gu) and np.isfinite(gv)):
        return 0.0, 0.0

    var = max(var1, var2)
    diff = float(np.hypot(lu - gu, lv - gv))

    # A spatially uniform residual translation is estimated more accurately
    # with every visible particle.  Switch to the local affine value only
    # when the symmetrised field gives clear evidence of nonuniformity.
    if var < 0.72 and diff < 0.62:
        u, v = gu, gv
    else:
        u, v = lu, lv

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -15.0, 15.0)), float(np.clip(v, -15.0, 15.0))
