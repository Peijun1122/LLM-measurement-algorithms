import numpy as np
from scipy import ndimage as nd

CX = 63.5
CY = 63.5


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, G):
    R = np.asarray(A, float) - np.asarray(G, float)
    med = float(np.median(R))
    R = R - med
    mad = 1.4826 * float(np.median(np.abs(R)))
    pos = R[R > 0.0]
    frac0 = float(np.mean(R == 0.0))
    if pos.size > 32:
        q90 = float(np.percentile(pos, 90.0))
        if frac0 > 0.45 or mad < 0.02 * q90:
            mad = max(mad, 0.12 * q90)
    return R, max(mad, 1e-6)


def _coarse(RA, RB, sig, weighted):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    PA = np.maximum(RA - 0.20 * sig, 0.0)
    PB = np.maximum(RB - 0.20 * sig, 0.0)
    if weighted:
        w = np.exp(-((X - CX) ** 2 + (Y - CY) ** 2) /
                   (2.0 * 16.0 * 16.0))
        PA = PA * w
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)
    ).real)
    rad = 13
    c0 = n0 // 2
    S = C[c0 - rad:c0 + rad + 1, c0 - rad:c0 + rad + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u = float(ii - rad)
    v = float(jj - rad)
    if 0 < ii < S.shape[1] - 1:
        u += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    if 0 < jj < S.shape[0] - 1:
        v += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    return u, v


def _fit(RA, RB, sig0, p0, half, sigma_pos, levels, ridge_slope, K):
    # K=1: translation; K=3: affine (1, x, y).
    c0 = 64 - half
    c1 = 64 + half
    Yg, Xg = np.mgrid[c0:c1, c0:c1].astype(float)
    n = 2 * half
    xn = (Xg - CX) / 10.0
    yn = (Yg - CY) / 10.0
    if K == 1:
        phi = np.ones((n * n, 1), float)
    else:
        phi = np.stack((np.ones(n * n, float),
                        xn.ravel(), yn.ravel()), axis=1)
    if sigma_pos is None:
        wpos = np.ones((n, n), float)
    else:
        wpos = np.exp(-((Xg - CX) ** 2 + (Yg - CY) ** 2) /
                      (2.0 * sigma_pos * sigma_pos))

    p = np.asarray(p0, float).copy()
    if p.size != 2 * K or not np.all(np.isfinite(p)):
        p = np.zeros(2 * K, float)

    for sg, iters in levels:
        if sg > 0.0:
            af = nd.gaussian_filter(RA, sg, mode='nearest')
            b = nd.gaussian_filter(RB, sg, mode='nearest')
        else:
            af = RA
            b = RB
        a = af[c0:c1, c0:c1]

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)

        bsp = nd.spline_filter(b, order=3, mode='nearest')
        bxsp = nd.spline_filter(bx, order=3, mode='nearest')
        bysp = nd.spline_filter(by, order=3, mode='nearest')

        ma = float(np.median(a))
        sa = 1.4826 * float(np.median(np.abs(a - ma)))
        mb = float(np.median(b))
        sb = 1.4826 * float(np.median(np.abs(b - mb)))
        sl = max(sa, sb, 0.22 * sig0, 1e-6)

        for _ in range(iters):
            U = (phi @ p[:K]).reshape(n, n)
            V = (phi @ p[K:]).reshape(n, n)
            U = np.clip(U, -15.0, 15.0)
            V = np.clip(V, -15.0, 15.0)
            xx = Xg + U
            yy = Yg + V
            valid = ((xx >= 1.3) & (xx <= RA.shape[1] - 2.3) &
                     (yy >= 1.3) & (yy <= RA.shape[0] - 2.3))
            if np.count_nonzero(valid) < 2 * K + 8:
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

            # Only a signal present in both warped images may vote.
            pa = np.maximum(a, 0.0)
            pb = np.maximum(Bw, 0.0)
            gate = np.clip(np.sqrt(pa * pb) / (1.25 * sl), 0.0, 1.0)

            usable = valid & (gate > 0.035)
            if np.count_nonzero(usable) < 2 * K + 6:
                break
            rv = r[usable]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.15 * sl, 0.48 * rms, 1e-9)
            w = wpos * valid * gate / (1.0 + (r / sc) ** 2)

            wf = w.ravel()
            sel = wf > 1e-7
            if np.count_nonzero(sel) < 2 * K + 6:
                break

            ws = wf[sel]
            rs = r.ravel()[sel]
            gxs = gx.ravel()[sel]
            gys = gy.ravel()[sel]
            ph = phi[sel]

            J = np.empty((ws.size, 2 * K), float)
            J[:, :K] = gxs[:, None] * ph
            J[:, K:] = gys[:, None] * ph
            H = J.T @ (J * ws[:, None])
            rhs = J.T @ (ws * rs)

            diag = np.zeros(2 * K, float)
            diag[0] = 1e-10
            diag[K] = 1e-10
            for j in range(1, K):
                diag[j] = ridge_slope
                diag[K + j] = ridge_slope
            tr = float(np.trace(H)) / (2.0 * K) + 1e-12
            H.flat[::2 * K + 1] += tr * diag + 1e-12

            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -0.85, 0.85)
            dp[K] = np.clip(dp[K], -0.85, 0.85)
            for j in range(1, K):
                dp[j] = np.clip(dp[j], -0.35, 0.35)
                dp[K + j] = np.clip(dp[K + j], -0.35, 0.35)
            p += dp
            if abs(dp[0]) + abs(dp[K]) < 7e-4:
                break
    return p


def _count_particles(R, sig):
    S = nd.gaussian_filter(R, 0.8, mode='nearest')
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    return int(np.count_nonzero((S == mx) & (S > 1.9 * sig)))


def _one(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    frac_g = max(float(np.mean(A == G)), float(np.mean(B == G)))
    force_rigid = frac_g > 0.65

    RA, sigA = _prep(A, G)
    RB, sigB = _prep(B, G)
    sig = max(sigA, sigB)

    u0, v0 = _coarse(RA, RB, sig, True)

    cnt = _count_particles(RA, sigA)
    dens = max(float(cnt), 20.0) / 16384.0
    sigma_aff = float(np.clip(np.sqrt(8.0 / (2.0 * np.pi * dens)),
                              7.0, 11.5))

    pc = _fit(RA, RB, sig,
              np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float),
              32, sigma_aff,
              ((1.10, 4), (0.50, 4), (0.0, 3)),
              0.004, 3)
    if not np.all(np.isfinite(pc)):
        pc = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    # Narrow-band refinement around the centre.
    fine = _fit(RA, RB, sig, pc, 18,
                max(5.0, 0.62 * sigma_aff),
                ((0.45, 3), (0.0, 3)),
                0.012, 3)

    # Global rigid estimate, initialized independently by unweighted correlation.
    gu0, gv0 = _coarse(RA, RB, sig, False)
    pg = _fit(RA, RB, sig, np.array([gu0, gv0], float),
              62, None, ((0.9, 3), (0.0, 3)), 0.0, 1)
    if not np.all(np.isfinite(pg)):
        pg = np.array([gu0, gv0], float)

    if force_rigid:
        return float(pg[0]), float(pg[1])

    # Variation of the coarse affine field at +-12 pixels from the centre.
    var = 1.2 * max(abs(pc[1]), abs(pc[2]), abs(pc[4]), abs(pc[5]))
    diffc = float(np.hypot(pc[0] - pg[0], pc[3] - pg[1]))

    # A genuinely uniform residual state uses every particle equally, making
    # full and complementary-half estimates consistent.
    if np.isfinite(var) and var < 0.14 and diffc < 0.24:
        return float(pg[0]), float(pg[1])

    use = pc
    if np.all(np.isfinite(fine)):
        d_ic = float(np.hypot(fine[0] - pc[0], fine[3] - pc[3]))
        if d_ic < 1.0:
            use = fine
    return float(use[0]), float(use[3])


def estimate(A, B, G):
    u1, v1 = _one(A, B, G)
    u2, v2 = _one(B, A, G)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -15.0, 15.0)), float(np.clip(v, -15.0, 15.0))
