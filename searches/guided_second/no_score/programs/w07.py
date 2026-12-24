import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    r = np.asarray(I, float) - np.asarray(G, float)
    r -= np.median(r)
    r = r - nd.gaussian_filter(r, 3.5)          # remove broad residual illumination/background
    r = nd.gaussian_filter(r, 0.5)              # suppress pixel noise, keep 2-3 px particles
    q = np.percentile(r, 99.5)
    if q > 1e-9:
        r = r / q                                # roughly equalise frame brightness
    return r


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _corr(A, B, cx, cy, sigma, R, XX, YY):
    n, m = A.shape
    w = np.exp(-((XX - cx) ** 2 + (YY - cy) ** 2) / (2.0 * sigma * sigma))
    sw = w.sum() + 1e-12
    aw = (A - (A * w).sum() / sw) * w
    bw = (B - (B * w).sum() / sw) * w
    F = np.conj(np.fft.rfft2(aw)) * np.fft.rfft2(bw)
    C = np.fft.fftshift(np.fft.irfft2(F, s=A.shape))
    h, c = n // 2, m // 2
    reg = C[h - R:h + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(reg), reg.shape)
    gj, gi = h - R + j, c - R + i
    loc = C[gj - 1:gj + 2, gi - 1:gi + 2]
    b = loc.min()
    D = np.log(np.maximum(loc - b, 0.0) + 1e-12)
    dx = _p3(D[1, 0], D[1, 1], D[1, 2])
    dy = _p3(D[0, 1], D[1, 1], D[2, 1])
    u = float(gi - c + dx)
    v = float(gj - h + dy)
    sd = C.std()
    q = float((C[gj, gi] - C.mean()) / (sd + 1e-12))
    return u, v, q


def _initial(A, B, XX, YY):
    n, m = A.shape
    cx, cy = (m - 1) / 2.0, (n - 1) / 2.0
    u0, v0, q0 = _corr(A, B, cx, cy, 12.0, 9, XX, YY)
    if q0 < 3.0:
        u1, v1, q1 = _corr(A, B, cx, cy, 17.0, 9, XX, YY)
        if q1 > q0:
            u0, v0, q0 = u1, v1, q1

    sn = 11.0 if q0 < 3.5 else 9.5
    off = 12.0
    pts = ((off, 0.0), (-off, 0.0), (0.0, off), (0.0, -off))
    Z, Dv, wb = [], [], []
    for dx, dy in pts:
        uu, vv, qq = _corr(A, B, cx + dx, cy + dy, sn, 9, XX, YY)
        wt = float(np.clip((qq - 2.0) / 5.0, 0.02, 1.0))
        Z.append([dx / 16.0, dy / 16.0])
        Dv.append([uu - u0, vv - v0])
        wb.append(wt)
    Z = np.asarray(Z, float)
    Dv = np.asarray(Dv, float)
    wb = np.asarray(wb, float)

    W = wb.copy()
    beta = np.zeros((2, 2), float)
    for _ in range(3):
        H2 = Z.T @ (W[:, None] * Z) + np.eye(2) * 1e-4
        rhs = Z.T @ (W[:, None] * Dv)
        beta = np.linalg.solve(H2, rhs)
        res = Dv - Z @ beta
        dist = np.sqrt((res * res).sum(axis=1))
        W = wb / (1.0 + (dist / 0.8) ** 2)
    beta = np.clip(beta, -20.0, 20.0)

    p = np.zeros(12, float)
    p[0], p[6] = u0, v0
    p[1], p[2] = beta[0, 0], beta[1, 0]
    p[7], p[8] = beta[0, 1], beta[1, 1]
    return p, u0, v0


def _level(A, B, p, sigma_s, blur, iters, XX, YY):
    n, m = A.shape
    if blur > 0.0:
        aa = nd.gaussian_filter(A, blur)
        bb = nd.gaussian_filter(B, blur)
    else:
        aa, bb = A, B

    gx = np.gradient(bb, axis=1)
    gy = np.gradient(bb, axis=0)
    cb = nd.spline_filter(bb, order=3, mode='nearest')
    cgx = nd.spline_filter(gx, order=3, mode='nearest')
    cgy = nd.spline_filter(gy, order=3, mode='nearest')

    cx, cy = (m - 1) / 2.0, (n - 1) / 2.0
    rad = int(np.ceil(2.8 * sigma_s))
    x0, x1 = max(0, int(np.floor(cx - rad))), min(m, int(np.ceil(cx + rad)) + 1)
    y0, y1 = max(0, int(np.floor(cy - rad))), min(n, int(np.ceil(cy + rad)) + 1)

    Xc = XX[y0:y1, x0:x1]
    Yc = YY[y0:y1, x0:x1]
    ac = aa[y0:y1, x0:x1]
    shape = ac.shape
    wsp = np.exp(-((Xc - cx) ** 2 + (Yc - cy) ** 2) / (2.0 * sigma_s * sigma_s))

    Xn = (Xc - cx) / 16.0
    Yn = (Yc - cy) / 16.0
    basis = np.stack([np.ones_like(Xn), Xn, Yn, Xn * Xn, Xn * Yn, Yn * Yn], axis=-1)
    Bf = basis.reshape(-1, 6)
    N = Bf.shape[0]
    wspf = wsp.ravel()
    Xf, Yf = Xc.ravel(), Yc.ravel()
    amp = float(np.percentile(np.abs(ac), 99.5)) + 1e-6

    for _ in range(iters):
        U = (Bf @ p[:6]).reshape(shape)
        V = (Bf @ p[6:]).reshape(shape)
        xx = Xc + U
        yy = Yc + V
        valid = (xx >= 0.0) & (xx <= m - 1.0) & (yy >= 0.0) & (yy <= n - 1.0)

        bw = nd.map_coordinates(cb, [yy, xx], order=3, mode='nearest', prefilter=False)
        gxw = nd.map_coordinates(cgx, [yy, xx], order=3, mode='nearest', prefilter=False)
        gyw = nd.map_coordinates(cgy, [yy, xx], order=3, mode='nearest', prefilter=False)
        rr = bw - ac

        sel = valid & (wsp > 0.05)
        if int(sel.sum()) < 10:
            break
        rs = rr[sel]
        med = np.median(rs)
        sig = 1.4826 * np.median(np.abs(rs - med))
        c = max(2.8 * sig, 0.15 * amp)

        wr = 1.0 / (1.0 + (rr / c) ** 2)
        W = (wsp * wr * valid).ravel()

        gxf = gxw.ravel()
        gyf = gyw.ravel()
        J = np.empty((N, 12), float)
        J[:, :6] = gxf[:, None] * Bf
        J[:, 6:] = gyf[:, None] * Bf
        rv = rr.ravel()

        H = J.T @ (J * W[:, None])
        g = J.T @ (W * rv)

        scale = max(np.trace(H) / 12.0, 1e-12)
        hu = max(H[0, 0], 1e-6 * scale, 1e-12)
        hv = max(H[6, 6], 1e-6 * scale, 1e-12)
        H[0, 0] += 1e-8 * hu
        H[6, 6] += 1e-8 * hv
        for k in (1, 2):
            H[k, k] += 1e-3 * hu
            H[k + 6, k + 6] += 1e-3 * hv
        for k in (3, 4, 5):
            H[k, k] += 8e-3 * hu
            H[k + 6, k + 6] += 8e-3 * hv
        H += np.eye(12) * (1e-10 * scale)

        try:
            dp = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break

        dp[0] = np.clip(dp[0], -1.0, 1.0)
        dp[6] = np.clip(dp[6], -1.0, 1.0)
        il = [1, 2, 7, 8]
        iq = [3, 4, 5, 9, 10, 11]
        dp[il] = np.clip(dp[il], -0.6, 0.6)
        dp[iq] = np.clip(dp[iq], -0.4, 0.4)
        p = p + dp

        p[0] = np.clip(p[0], -11.5, 11.5)
        p[6] = np.clip(p[6], -11.5, 11.5)
        p[il] = np.clip(p[il], -25.0, 25.0)
        p[iq] = np.clip(p[iq], -15.0, 15.0)

        if abs(dp[0]) + abs(dp[6]) < 3e-4 and abs(dp[1]) + abs(dp[2]) + abs(dp[7]) + abs(dp[8]) < 1e-3:
            break
    return p


def estimate(A, B, G):
    A0 = _prep(A, G)
    B0 = _prep(B, G)
    n, m = A0.shape
    YY, XX = np.mgrid[:n, :m].astype(float)

    p, u_init, v_init = _initial(A0, B0, XX, YY)
    p = _level(A0, B0, p, 16.0, 0.80, 5, XX, YY)
    p = _level(A0, B0, p, 13.0, 0.35, 4, XX, YY)
    p = _level(A0, B0, p, 11.0, 0.00, 4, XX, YY)

    # Correction from the centre point to the mean over the central 10x10 pixels.
    q10 = 8.25 / 256.0
    u = p[0] + (p[3] + p[5]) * q10
    v = p[6] + (p[9] + p[11]) * q10
    if not np.isfinite(u):
        u = u_init
    if not np.isfinite(v):
        v = v_init
    return float(u), float(v)
