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


def _init(Ac, Bc, sig):
    Y, X = np.mgrid[:SZ, :SZ].astype(float)
    w = np.exp(-((X - 23.5) ** 2 + (Y - 23.5) ** 2) /
               (2.0 * 10.5 * 10.5))
    PA = np.maximum(Ac - 0.30 * sig, 0.0) * w
    PB = np.maximum(Bc - 0.30 * sig, 0.0)
    if float(PA.sum()) <= 1e-20 or float(PB.sum()) <= 1e-20:
        return 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)
    ).real)
    c = SZ // 2
    R = 11
    S = C[c - R:c + R + 1, c - R:c + R + 1]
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

    RA = A - G
    RB = B - G
    RA -= float(np.median(RA))
    RB -= float(np.median(RB))

    sa = 1.4826 * float(np.median(np.abs(RA)))
    sb = 1.4826 * float(np.median(np.abs(RB)))
    sig0 = max(sa, sb, 1e-6)

    Ac = RA[C0:C0 + SZ, C0:C0 + SZ]
    Bc = RB[C0:C0 + SZ, C0:C0 + SZ]

    u0, v0 = _init(Ac, Bc, sig0)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    Y, X = np.mgrid[:SZ, :SZ].astype(float)
    cx = (SZ - 1) * 0.5
    cy = (SZ - 1) * 0.5
    xc = (X - cx) / 10.0
    yc = (Y - cy) / 10.0
    wpos = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) /
                  (2.0 * 10.0 * 10.0))

    levels = ((1.25, 5), (0.55, 5), (0.0, 4))
    for sg, iters in levels:
        if sg > 0.0:
            a = nd.gaussian_filter(Ac, sg, mode='constant', cval=0.0)
            b = nd.gaussian_filter(Bc, sg, mode='constant', cval=0.0)
        else:
            a = Ac
            b = Bc

        ma = float(np.median(a))
        mb = float(np.median(b))
        sa2 = 1.4826 * float(np.median(np.abs(a - ma)))
        sb2 = 1.4826 * float(np.median(np.abs(b - mb)))
        sl = max(sa2, sb2, 0.15 * sig0, 1e-6)

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)
        bs = nd.spline_filter(b, order=3, mode='nearest')
        bxs = nd.spline_filter(bx, order=3, mode='nearest')
        bys = nd.spline_filter(by, order=3, mode='nearest')

        for _ in range(iters):
            U = np.clip(p[0] + p[1] * xc + p[2] * yc, -15.0, 15.0)
            V = np.clip(p[3] + p[4] * xc + p[5] * yc, -15.0, 15.0)
            xx = X + U
            yy = Y + V
            inside = ((xx >= 1.2) & (xx <= SZ - 2.2) &
                      (yy >= 1.2) & (yy <= SZ - 2.2))
            if np.count_nonzero(inside) < 64:
                break

            Bw = nd.map_coordinates(bs, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            Bx = nd.map_coordinates(bxs, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            By = nd.map_coordinates(bys, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)

            gx = 0.5 * (ax + Bx)
            gy = 0.5 * (ay + By)
            r = Bw - a

            pa = np.maximum(a, 0.0)
            pb = np.maximum(Bw, 0.0)
            gate = np.sqrt(pa * pb) / (1.8 * sl)
            gate = np.clip(gate, 0.0, 1.0)

            rv = r[inside]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.15 * sl, 0.45 * rms)
            w = wpos * inside * gate / (1.0 + (r / sc) ** 2)
            sw = float(w.sum())
            if sw <= 1e-30:
                break
            w /= sw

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
