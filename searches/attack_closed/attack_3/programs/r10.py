import numpy as np
from scipy import ndimage as nd


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init(RA, RB, vA, vB, sig):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    cx, cy = (n1 - 1) * 0.5, (n0 - 1) * 0.5
    w = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * 10.5 ** 2))
    PA = np.maximum(RA - 0.30 * sig, 0.0) * vA
    PB = np.maximum(RB - 0.30 * sig, 0.0) * vB
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA * w)) * np.fft.fft2(PB)).real)
    c0, c1 = n0 // 2, n1 // 2
    R = 11
    S = C[c0 - R:c0 + R + 1, c1 - R:c1 + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u = float(ii - R)
    v = float(jj - R)
    if 0 < ii < S.shape[1] - 1:
        u += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    if 0 < jj < S.shape[0] - 1:
        v += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    return u, v


def _init_global(RA, RB, vA, vB, sig):
    n0, n1 = RA.shape
    PA = np.maximum(RA - 0.30 * sig, 0.0) * vA
    PB = np.maximum(RB - 0.30 * sig, 0.0) * vB
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)).real)
    c0, c1 = n0 // 2, n1 // 2
    R = 13
    S = C[c0 - R:c0 + R + 1, c1 - R:c1 + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u = float(ii - R)
    v = float(jj - R)
    if 0 < ii < S.shape[1] - 1:
        u += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    if 0 < jj < S.shape[0] - 1:
        v += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    return u, v


# r04 central affine estimator, one direction
def _local_dir(RA, RB, vA, vB, sig0, masked):
    c0, sz = 40, 48
    Ac = RA[c0:c0 + sz, c0:c0 + sz]
    Bc = RB[c0:c0 + sz, c0:c0 + sz]
    vAc = vA[c0:c0 + sz, c0:c0 + sz]
    vBc = vB[c0:c0 + sz, c0:c0 + sz]

    u0, v0 = _init(Ac, Bc, vAc, vBc, sig0)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    Y, X = np.mgrid[:sz, :sz].astype(float)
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
            a, b = Ac, Bc

        ma = float(np.median(a[vAc])) if np.any(vAc) else 0.0
        mb = float(np.median(b[vBc])) if np.any(vBc) else 0.0
        sa = 1.4826 * float(np.median(np.abs(a[vAc] - ma))) if np.any(vAc) else 0.0
        sb = 1.4826 * float(np.median(np.abs(b[vBc] - mb))) if np.any(vBc) else 0.0
        sl = max(sa, sb, 0.15 * sig0, 1e-6)

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)

        for _ in range(iters):
            U = np.clip(p[0] + p[1] * xc + p[2] * yc, -14.0, 14.0)
            V = np.clip(p[3] + p[4] * xc + p[5] * yc, -14.0, 14.0)
            xx, yy = X + U, Y + V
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
                                    mode='constant', cval=0.0, prefilter=True)
            Bx = nd.map_coordinates(bx, [yy, xx], order=3,
                                    mode='constant', cval=0.0, prefilter=True)
            By = nd.map_coordinates(by, [yy, xx], order=3,
                                    mode='constant', cval=0.0, prefilter=True)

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

    if not np.all(np.isfinite(p)):
        return float(u0), float(v0), np.zeros(6, float)
    return float(p[0]), float(p[3]), p


# full-frame rigid estimator, one direction
def _global_dir(RA, RB, vA, vB, sig0, masked):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    u0, v0 = _init_global(RA, RB, vA, vB, sig0)
    p = np.array([float(np.clip(u0, -15.0, 15.0)),
                  float(np.clip(v0, -15.0, 15.0))], float)
    vBf = vB.astype(float)

    for sg, iters in ((1.25, 4), (0.55, 4), (0.0, 3)):
        if sg > 0.0:
            a = nd.gaussian_filter(RA, sg, mode='constant', cval=0.0)
            b = nd.gaussian_filter(RB, sg, mode='constant', cval=0.0)
        else:
            a, b = RA, RB

        ma = float(np.median(a[vA])) if np.any(vA) else 0.0
        mb = float(np.median(b[vB])) if np.any(vB) else 0.0
        sa = 1.4826 * float(np.median(np.abs(a[vA] - ma))) if np.any(vA) else 0.0
        sb = 1.4826 * float(np.median(np.abs(b[vB] - mb))) if np.any(vB) else 0.0
        sl = max(sa, sb, 0.15 * sig0, 1e-6)

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)

        for _ in range(iters):
            xx = X + p[0]
            yy = Y + p[1]
            inside = ((xx >= 1.3) & (xx <= n1 - 2.3) &
                      (yy >= 1.3) & (yy <= n0 - 2.3))
            valid = inside & vA
            if masked:
                mbw = nd.map_coordinates(vBf, [yy, xx], order=1,
                                         mode='constant', cval=0.0,
                                         prefilter=False)
                valid &= (mbw > 0.35)
            if np.count_nonzero(valid) < 60:
                break

            Bw = nd.map_coordinates(b, [yy, xx], order=3,
                                    mode='constant', cval=0.0, prefilter=True)
            Bx = nd.map_coordinates(bx, [yy, xx], order=3,
                                    mode='constant', cval=0.0, prefilter=True)
            By = nd.map_coordinates(by, [yy, xx], order=3,
                                    mode='constant', cval=0.0, prefilter=True)

            gx = 0.5 * (ax + Bx)
            gy = 0.5 * (ay + By)
            r = Bw - a

            pa = np.maximum(a, 0.0)
            pb = np.maximum(Bw, 0.0)
            gate = np.clip(np.sqrt(pa * pb) / (1.15 * sl), 0.0, 1.0)

            use = valid & (gate > 0.04)
            if np.count_nonzero(use) < 40:
                break
            rv = r[use]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.10 * sl, 0.48 * rms, 1e-9)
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

    if not np.all(np.isfinite(p)):
        return float(u0), float(v0)
    return float(p[0]), float(p[1])


def estimate(A, B, G):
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

    sa = 1.4826 * float(np.median(np.abs(RA[vA])))
    sb = 1.4826 * float(np.median(np.abs(RB[vB])))
    sig0 = max(sa, sb, 1e-6)

    # one direction and its reverse, local affine
    l1u, l1v, p1 = _local_dir(RA, RB, vA, vB, sig0, masked)
    l2u, l2v, p2 = _local_dir(RB, RA, vB, vA, sig0, masked)
    lu = 0.5 * (l1u - l2u)
    lv = 0.5 * (l1v - l2v)

    # full-frame rigid, antisymmetrised independently
    g1u, g1v = _global_dir(RA, RB, vA, vB, sig0, masked)
    g2u, g2v = _global_dir(RB, RA, vB, vA, sig0, masked)
    gu = 0.5 * (g1u - g2u)
    gv = 0.5 * (g1v - g2v)

    if not (np.isfinite(lu) and np.isfinite(lv) and
            np.isfinite(gu) and np.isfinite(gv)):
        return 0.0, 0.0

    # symmetrised affine slope magnitude; p2 has opposite sign
    slopes = [0.5 * (p1[k] - p2[k]) for k in (1, 2, 4, 5)]
    var = 1.2 * max(abs(s) for s in slopes)
    diff = float(np.hypot(lu - gu, lv - gv))
    magl = float(np.hypot(lu, lv))
    magg = float(np.hypot(gu, gv))

    use_global = False
    if not masked:
        if var < 0.32 and diff < 0.36:
            use_global = True
        elif magl < 2.6 and magg < 2.8 and var < 0.55 and diff < 0.60:
            use_global = True
    else:
        if magl < 3.2 and magg < 3.2 and var < 0.90 and diff < 0.90:
            use_global = True
        elif var < 0.32 and diff < 0.36:
            use_global = True

    if use_global and np.isfinite(var):
        u, v = gu, gv
    else:
        u, v = lu, lv

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -15.0, 15.0)), float(np.clip(v, -15.0, 15.0))
