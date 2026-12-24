import numpy as np
from scipy import ndimage as nd


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, G, masked):
    R = np.asarray(A, float) - np.asarray(G, float)
    if masked:
        valid = (A != G)
    else:
        valid = np.ones(R.shape, bool)
    med = float(np.median(R))
    R = R - med
    R[~valid] = 0.0
    sig = 1.4826 * float(np.median(np.abs(R)))
    sig = max(sig, 1e-6)
    P = np.maximum(R - 0.30 * sig, 0.0) * valid
    return R, P, sig, valid


def _coarse(PA, PB, sigma, rad):
    n0, n1 = PA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    cx, cy = (n1 - 1) * 0.5, (n0 - 1) * 0.5
    w = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma * sigma))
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


def _fit_affine(RA, RB, sig, u0, v0):
    c0, sz = 40, 48
    A = RA[c0:c0 + sz, c0:c0 + sz]
    B = RB[c0:c0 + sz, c0:c0 + sz]
    Y, X = np.mgrid[:sz, :sz].astype(float)
    xc = (X - 23.5) / 10.0
    yc = (Y - 23.5) / 10.0
    wpos = np.exp(-((X - 23.5) ** 2 + (Y - 23.5) ** 2) /
                  (2.0 * 9.0 * 9.0))
    p = np.array([float(np.clip(u0, -12, 12)), 0.0, 0.0,
                  float(np.clip(v0, -12, 12)), 0.0, 0.0], float)
    levels = ((1.25, 5), (0.55, 5), (0.0, 4))

    for sg, iters in levels:
        if sg > 0.0:
            a = nd.gaussian_filter(A, sg, mode='nearest')
            b = nd.gaussian_filter(B, sg, mode='nearest')
        else:
            a, b = A, B
        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)
        bsp = nd.spline_filter(b, order=3, mode='nearest')
        bxsp = nd.spline_filter(bx, order=3, mode='nearest')
        bysp = nd.spline_filter(by, order=3, mode='nearest')

        for _ in range(iters):
            U = np.clip(p[0] + p[1] * xc + p[2] * yc, -14.0, 14.0)
            V = np.clip(p[3] + p[4] * xc + p[5] * yc, -14.0, 14.0)
            xx, yy = X + U, Y + V
            valid = ((xx >= 1.2) & (xx <= sz - 2.2) &
                     (yy >= 1.2) & (yy <= sz - 2.2))
            if np.count_nonzero(valid) < 30:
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
            gate = np.clip(sigl / (2.2 * sig), 0.0, 1.0)
            rv = r[valid]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.15 * sig, 0.45 * rms, 1e-9)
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
                H[k, k] += tr * 2.0e-3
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
            if abs(dp[0]) + abs(dp[3]) < 8e-4:
                break

    if not (np.isfinite(p[0]) and np.isfinite(p[3])):
        return float(u0), float(v0), np.zeros(6, float)
    return float(p[0]), float(p[3]), p


def _fit_rigid(RA, RB, validA, validB, sig, u0, v0):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    vBf = validB.astype(float)
    has_gap = not bool(np.all(validB))
    p = np.array([float(np.clip(u0, -12, 12)),
                  float(np.clip(v0, -12, 12))], float)
    levels = ((1.0, 3), (0.0, 3))

    for sg, iters in levels:
        if sg > 0.0:
            a = nd.gaussian_filter(RA, sg, mode='nearest')
            b = nd.gaussian_filter(RB, sg, mode='nearest')
        else:
            a, b = RA, RB
        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)
        bsp = nd.spline_filter(b, order=3, mode='nearest')
        bxsp = nd.spline_filter(bx, order=3, mode='nearest')
        bysp = nd.spline_filter(by, order=3, mode='nearest')

        for _ in range(iters):
            U = np.full((n0, n1), p[0], float)
            V = np.full((n0, n1), p[1], float)
            xx, yy = X + U, Y + V
            inside = ((xx >= 1.2) & (xx <= n1 - 2.2) &
                      (yy >= 1.2) & (yy <= n0 - 2.2))
            valid = inside & validA
            if has_gap:
                mb = nd.map_coordinates(vBf, [yy, xx], order=1,
                                        mode='constant', cval=0.0,
                                        prefilter=False)
                valid &= (mb > 0.45)
            if np.count_nonzero(valid) < 16:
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
            gate = np.clip(sigl / (2.2 * sig), 0.0, 1.0)
            rv = r[valid]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.15 * sig, 0.45 * rms, 1e-9)
            w = valid * gate / (1.0 + (r / sc) ** 2)

            hxx = float(np.sum(w * gx * gx))
            hxy = float(np.sum(w * gx * gy))
            hyy = float(np.sum(w * gy * gy))
            rhsx = float(np.sum(w * gx * r))
            rhsy = float(np.sum(w * gy * r))
            tr = hxx + hyy
            if tr <= 1e-14:
                break
            hxx += 1e-10 * tr
            hyy += 1e-10 * tr
            det = hxx * hyy - hxy * hxy
            if det <= 1e-20:
                break
            du = -(hyy * rhsx - hxy * rhsy) / det
            dv = -(-hxy * rhsx + hxx * rhsy) / det
            if not (np.isfinite(du) and np.isfinite(dv)):
                break
            du = float(np.clip(du, -0.8, 0.8))
            dv = float(np.clip(dv, -0.8, 0.8))
            p[0] += du
            p[1] += dv
            if abs(du) + abs(dv) < 7e-4:
                break

    if not (np.isfinite(p[0]) and np.isfinite(p[1])):
        return float(u0), float(v0)
    return float(p[0]), float(p[1])


def _solve(RA, RB, PA, PB, validA, validB, sig, masked):
    if masked:
        u0, v0 = _coarse(PA, PB, 45.0, 10)
        return _fit_rigid(RA, RB, validA, validB, sig, u0, v0)

    u0, v0 = _coarse(PA[40:88, 40:88], PB[40:88, 40:88], 10.5, 11)
    lu, lv, p = _fit_affine(RA, RB, sig, u0, v0)

    var = 0.0
    for dx, dy in ((1.6, 0.0), (-1.6, 0.0), (0.0, 1.6),
                   (0.0, -1.6), (1.1, 1.1), (-1.1, -1.1)):
        var = max(var, abs(p[1] * dx + p[2] * dy),
                  abs(p[4] * dx + p[5] * dy))
    if var > 1.0:
        return lu, lv

    gu, gv = _fit_rigid(RA, RB, validA, validB, sig, lu, lv)
    gd = float(np.hypot(gu - lu, gv - lv))
    if gd < 0.28 or (gd < 0.48 and var < 0.55):
        return gu, gv
    return lu, lv


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    eq = max(int(np.count_nonzero(A == G)), int(np.count_nonzero(B == G)))
    masked = eq > 4

    RA, PA, sigA, validA = _prep(A, G, masked)
    RB, PB, sigB, validB = _prep(B, G, masked)
    sig = max(sigA, sigB)

    u1, v1 = _solve(RA, RB, PA, PB, validA, validB, sig, masked)
    u2, v2 = _solve(RB, RA, PB, PA, validB, validA, sig, masked)

    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -15.0, 15.0)), float(np.clip(v, -15.0, 15.0))
