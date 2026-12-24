import numpy as np
from scipy import ndimage as nd


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = float(np.median(x))
    return max(1.4826 * float(np.median(np.abs(x - m))), 1e-6)


def _global_init(RA, RB, vA, vB, sig):
    n0, n1 = RA.shape
    t = 0.30 * sig
    PA = np.maximum(RA - t, 0.0) * vA
    PB = np.maximum(RB - t, 0.0) * vB
    if float(PA.sum()) <= 1e-20 or float(PB.sum()) <= 1e-20:
        return 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)
    ).real)
    c0, c1 = n0 // 2, n1 // 2
    R = 6
    S = C[c0 - R:c0 + R + 1, c1 - R:c1 + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u = float(ii - R)
    v = float(jj - R)
    if 0 < ii < S.shape[1] - 1:
        u += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    if 0 < jj < S.shape[0] - 1:
        v += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    return u, v


def _global_dir(RA, RB, vA, vB, sig0):
    n0, n1 = RA.shape
    u0, v0 = _global_init(RA, RB, vA, vB, sig0)
    p = np.array([u0, v0], float)

    Y, X = np.mgrid[:n0, :n1].astype(float)
    vBf = vB.astype(float)

    for sg, iters in ((0.8, 4), (0.0, 4)):
        if sg > 0.0:
            a = nd.gaussian_filter(RA, sg, mode='constant', cval=0.0)
            b = nd.gaussian_filter(RB, sg, mode='constant', cval=0.0)
        else:
            a = RA
            b = RB

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)

        bs = nd.spline_filter(b, order=3, mode='nearest')
        bxs = nd.spline_filter(bx, order=3, mode='nearest')
        bys = nd.spline_filter(by, order=3, mode='nearest')

        vals_a = a[vA] if np.any(vA) else np.array([0.0])
        vals_b = b[vB] if np.any(vB) else np.array([0.0])
        sl = max(_mad(vals_a), _mad(vals_b), 0.15 * sig0, 1e-6)

        for _ in range(iters):
            xx = X + p[0]
            yy = Y + p[1]
            inside = ((xx >= 1.2) & (xx <= n1 - 2.2) &
                      (yy >= 1.2) & (yy <= n0 - 2.2))
            valid = inside & vA
            mbw = nd.map_coordinates(vBf, [yy, xx], order=1,
                                     mode='constant', cval=0.0,
                                     prefilter=False)
            valid &= (mbw > 0.35)
            if np.count_nonzero(valid) < 32:
                break

            Bw = nd.map_coordinates(bs, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=False)
            Bx = nd.map_coordinates(bxs, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=False)
            By = nd.map_coordinates(bys, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=False)

            gx = 0.5 * (ax + Bx)
            gy = 0.5 * (ay + By)
            r = Bw - a

            sigl = np.maximum(a, 0.0) + np.maximum(Bw, 0.0)
            gate = np.clip(sigl / (2.2 * sl), 0.0, 1.0)
            rv = r[valid]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.15 * sl, 0.45 * rms)
            w = valid * gate / (1.0 + (r / sc) ** 2)
            sw = float(w.sum())
            if sw <= 1e-25:
                break
            w = w / sw

            hxx = float(np.sum(w * gx * gx))
            hxy = float(np.sum(w * gx * gy))
            hyy = float(np.sum(w * gy * gy))
            rx = float(np.sum(w * gx * r))
            ry = float(np.sum(w * gy * r))
            tr = hxx + hyy
            if tr <= 1e-25:
                break
            hxx += 1e-10 * tr
            hyy += 1e-10 * tr
            det = hxx * hyy - hxy * hxy
            if det <= 1e-28:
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

    if not np.all(np.isfinite(p)):
        return float(u0), float(v0)
    return float(p[0]), float(p[1])


def _one(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n0, n1 = A.shape

    eqA = (A == G)
    eqB = (B == G)
    frac = max(float(eqA.mean()), float(eqB.mean()))
    masked = frac > 0.05

    RA = A - G
    RB = B - G
    if masked:
        vA = (~eqA)
        vB = (~eqB)
    else:
        vA = np.ones(A.shape, bool)
        vB = np.ones(B.shape, bool)

    if np.count_nonzero(vA) < 64 or np.count_nonzero(vB) < 64:
        return 0.0, 0.0

    ma = float(np.median(RA[vA]))
    mb = float(np.median(RB[vB]))
    RA = RA - ma
    RB = RB - mb
    RA[~vA] = 0.0
    RB[~vB] = 0.0

    sa = _mad(RA[vA])
    sb = _mad(RB[vB])
    sig0 = max(sa, sb, 1e-6)

    # Masked calls are the residual uniform-motion particle halves:
    # pool all surviving particles with a full-frame rigid fit.
    if masked:
        gu, gv = _global_dir(RA, RB, vA, vB, sig0)
        if (np.isfinite(gu) and np.isfinite(gv) and
                np.hypot(gu, gv) < 3.2):
            return float(gu), float(gv)

    # Otherwise, the proven local affine estimator.
    c0 = 40
    sz = 48
    Ac = RA[c0:c0 + sz, c0:c0 + sz]
    Bc = RB[c0:c0 + sz, c0:c0 + sz]
    vAc = vA[c0:c0 + sz, c0:c0 + sz]
    vBc = vB[c0:c0 + sz, c0:c0 + sz]

    Y, X = np.mgrid[:sz, :sz].astype(float)
    w0 = np.exp(-((X - 23.5) ** 2 + (Y - 23.5) ** 2) /
                (2.0 * 10.5 * 10.5))
    PA = np.maximum(Ac - 0.30 * sig0, 0.0) * vAc * w0
    PB = np.maximum(Bc - 0.30 * sig0, 0.0) * vBc
    if float(PA.sum()) > 1e-20 and float(PB.sum()) > 1e-20:
        C = np.fft.fftshift(np.fft.ifft2(
            np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)
        ).real)
        cc = sz // 2
        R = 11
        S = C[cc - R:cc + R + 1, cc - R:cc + R + 1]
        jj, ii = np.unravel_index(np.argmax(S), S.shape)
        u0 = float(ii - R)
        v0 = float(jj - R)
        if 0 < ii < S.shape[1] - 1:
            u0 += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
        if 0 < jj < S.shape[0] - 1:
            v0 += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    else:
        u0, v0 = 0.0, 0.0

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    xc = (X - 23.5) / 10.0
    yc = (Y - 23.5) / 10.0
    sigp = 11.0 if masked else 9.0
    wpos = np.exp(-((X - 23.5) ** 2 + (Y - 23.5) ** 2) /
                  (2.0 * sigp * sigp))
    vBf = vBc.astype(float)

    levels = ((0.8, 5), (0.0, 5)) if masked else ((1.25, 5), (0.55, 5), (0.0, 4))

    for sg, iters in levels:
        if sg > 0.0:
            a = nd.gaussian_filter(Ac, sg, mode='constant', cval=0.0)
            b = nd.gaussian_filter(Bc, sg, mode='constant', cval=0.0)
        else:
            a = Ac
            b = Bc

        va = vAc
        yax = float(np.median(a[va])) if np.any(va) else 0.0
        ybx = float(np.median(b[vBc])) if np.any(vBc) else 0.0
        sa2 = _mad(a[va]) if np.any(va) else 0.0
        sb2 = _mad(b[vBc]) if np.any(vBc) else 0.0
        sl = max(sa2, sb2, 0.15 * sig0, 1e-6)

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)

        for _ in range(iters):
            U = np.clip(p[0] + p[1] * xc + p[2] * yc, -14.0, 14.0)
            V = np.clip(p[3] + p[4] * xc + p[5] * yc, -14.0, 14.0)
            yy = Y + V
            xx = X + U
            inside = ((xx >= 1.2) & (xx <= sz - 2.2) &
                      (yy >= 1.2) & (yy <= sz - 2.2))
            valid = inside & vAc
            if masked:
                mbw = nd.map_coordinates(vBf, [yy, xx], order=1,
                                         mode='constant', cval=0.0,
                                         prefilter=False)
                valid &= (mbw > 0.35)
            if np.count_nonzero(valid) < 30:
                break

            Bw = nd.map_coordinates(b, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=True)
            Bx = nd.map_coordinates(bx, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=True)
            By = nd.map_coordinates(by, [yy, xx], order=3,
                                    mode='constant', cval=0.0,
                                    prefilter=True)

            gx = 0.5 * (ax + Bx)
            gy = 0.5 * (ay + By)
            r = Bw - a

            sigl = np.maximum(a, 0.0) + np.maximum(Bw, 0.0)
            gate = np.clip(sigl / (2.2 * sl), 0.0, 1.0)

            rv = r[valid]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.15 * sl, 0.45 * rms)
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
        return 0.0, 0.0
    return float(p[0]), float(p[3])


def estimate(A, B, G):
    u1, v1 = _one(A, B, G)
    u2, v2 = _one(B, A, G)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -15.0, 15.0)), float(np.clip(v, -15.0, 15.0))
