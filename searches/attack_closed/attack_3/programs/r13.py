import numpy as np
from scipy import ndimage as nd

CX = 63.5
CY = 63.5
C0 = 40
SZ = 48


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_full(RA, RB, vA, vB, sig):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    w = np.exp(-((X - CX) ** 2 + (Y - CY) ** 2) /
               (2.0 * 10.5 * 10.5))
    PA = np.maximum(RA - 0.30 * sig, 0.0) * vA * w
    PB = np.maximum(RB - 0.30 * sig, 0.0) * vB
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)
    ).real)
    c0, c1 = n0 // 2, n1 // 2
    R = 12
    S = C[c0 - R:c0 + R + 1, c1 - R:c1 + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u = float(ii - R)
    v = float(jj - R)
    if 0 < ii < S.shape[1] - 1:
        u += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    if 0 < jj < S.shape[0] - 1:
        v += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    return u, v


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

    sa = 1.4826 * float(np.median(np.abs(RA[vA])))
    sb = 1.4826 * float(np.median(np.abs(RB[vB])))
    sig0 = max(sa, sb, 1e-6)

    u0, v0 = _init_full(RA, RB, vA, vB, sig0)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    # Central A patch, coordinates in the full camera frame.
    Yg, Xg = np.mgrid[C0:C0 + SZ, C0:C0 + SZ].astype(float)
    xc = (Xg - CX) / 10.0
    yc = (Yg - CY) / 10.0

    vAc = vA[C0:C0 + SZ, C0:C0 + SZ]
    vBc = vB[C0:C0 + SZ, C0:C0 + SZ]
    vBf = vB.astype(float)

    sigp = 11.0 if masked else 9.0
    wpos = np.exp(-((Xg - CX) ** 2 + (Yg - CY) ** 2) /
                  (2.0 * sigp * sigp))

    levels = ((0.8, 5), (0.0, 5)) if masked else ((1.25, 5), (0.55, 5), (0.0, 4))

    for sg, iters in levels:
        if sg > 0.0:
            af = nd.gaussian_filter(RA, sg, mode='constant', cval=0.0)
            bf = nd.gaussian_filter(RB, sg, mode='constant', cval=0.0)
        else:
            af = RA
            bf = RB

        a = af[C0:C0 + SZ, C0:C0 + SZ]
        b_crop = bf[C0:C0 + SZ, C0:C0 + SZ]

        axf = np.gradient(af, axis=1)
        ayf = np.gradient(af, axis=0)
        ax = axf[C0:C0 + SZ, C0:C0 + SZ]
        ay = ayf[C0:C0 + SZ, C0:C0 + SZ]

        bx = np.gradient(bf, axis=1)
        by = np.gradient(bf, axis=0)

        bs = nd.spline_filter(bf, order=3, mode='nearest')
        bxs = nd.spline_filter(bx, order=3, mode='nearest')
        bys = nd.spline_filter(by, order=3, mode='nearest')

        if np.any(vAc):
            ma2 = float(np.median(a[vAc]))
            sa2 = 1.4826 * float(np.median(np.abs(a[vAc] - ma2)))
        else:
            sa2 = 0.0
        if np.any(vBc):
            mb2 = float(np.median(b_crop[vBc]))
            sb2 = 1.4826 * float(np.median(np.abs(b_crop[vBc] - mb2)))
        else:
            sb2 = 0.0
        sl = max(sa2, sb2, 0.15 * sig0, 1e-6)

        for _ in range(iters):
            U = np.clip(p[0] + p[1] * xc + p[2] * yc, -14.0, 14.0)
            V = np.clip(p[3] + p[4] * xc + p[5] * yc, -14.0, 14.0)
            xx = Xg + U
            yy = Yg + V

            inside = ((xx >= 1.2) & (xx <= n1 - 2.2) &
                      (yy >= 1.2) & (yy <= n0 - 2.2))
            valid = inside & vAc
            if masked:
                mbw = nd.map_coordinates(vBf, [yy, xx], order=1,
                                         mode='constant', cval=0.0,
                                         prefilter=False)
                valid &= (mbw > 0.35)
            if np.count_nonzero(valid) < 30:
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
