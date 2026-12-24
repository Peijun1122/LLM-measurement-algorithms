import numpy as np
from scipy import ndimage as nd


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init(RA, RB, validA, validB, sig):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    cx, cy = (n1 - 1) * 0.5, (n0 - 1) * 0.5
    w = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * 10.5 ** 2))
    PA = np.maximum(RA - 0.30 * sig, 0.0) * validA
    PB = np.maximum(RB - 0.30 * sig, 0.0) * validB
    F = np.conj(np.fft.fft2(PA * w)) * np.fft.fft2(PB)
    C = np.fft.fftshift(np.fft.ifft2(F).real)
    cyi, cxi = n0 // 2, n1 // 2
    R = 11
    S = C[cyi - R:cyi + R + 1, cxi - R:cxi + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    v = float(jj - R)
    u = float(ii - R)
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
        validA = (~eqA)
        validB = (~eqB)
    else:
        validA = np.ones(A.shape, bool)
        validB = np.ones(B.shape, bool)

    if np.count_nonzero(validA) < 64 or np.count_nonzero(validB) < 64:
        return 0.0, 0.0

    ma = float(np.median(RA[validA]))
    mb = float(np.median(RB[validB]))
    RA = RA - ma
    RB = RB - mb
    RA[~validA] = 0.0
    RB[~validB] = 0.0

    sa = 1.4826 * float(np.median(np.abs(RA[validA])))
    sb = 1.4826 * float(np.median(np.abs(RB[validB])))
    sig0 = max(sa, sb, 1e-6)

    # Central 48 x 48 around the measurement point (global 63.5, 63.5).
    c0 = 40
    sz = 48
    Ac = RA[c0:c0 + sz, c0:c0 + sz]
    Bc = RB[c0:c0 + sz, c0:c0 + sz]
    vAc = validA[c0:c0 + sz, c0:c0 + sz]
    vBc = validB[c0:c0 + sz, c0:c0 + sz]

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
            a = Ac
            b = Bc

        va = vAc
        yax = float(np.median(a[va]))
        ybx = float(np.median(b[vBc]))
        sig = max(1.4826 * float(np.median(np.abs(a[va] - yax))),
                  1.4826 * float(np.median(np.abs(b[vBc] - ybx))),
                  0.15 * sig0, 1e-6)

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)

        for _ in range(iters):
            U = p[0] + p[1] * xc + p[2] * yc
            V = p[3] + p[4] * xc + p[5] * yc
            U = np.clip(U, -14.0, 14.0)
            V = np.clip(V, -14.0, 14.0)
            yy = Y + V
            xx = X + U
            inside = (xx >= 1.2) & (xx <= sz - 2.2) & (yy >= 1.2) & (yy <= sz - 2.2)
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
            gate = np.clip(sigl / (2.2 * sig), 0.0, 1.0)

            rv = r[valid]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.15 * sig, 0.45 * rms)
            w = wpos * valid * gate / (1.0 + (r / sc) ** 2)

            gxx = gx * w
            gyy = gy * w
            J0, J1, J2 = gx, gx * xc, gx * yc
            J3, J4, J5 = gy, gy * xc, gy * yc
            cols = (J0, J1, J2, J3, J4, J5)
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
