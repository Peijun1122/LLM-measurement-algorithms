import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    h = d - nd.gaussian_filter(d, 3.0, mode='nearest')
    med = float(np.median(h))
    sig = 1.4826 * float(np.median(np.abs(h - med))) + 1e-9
    return np.clip((h - med) / sig, -25.0, 25.0)


def _fft_init(a, b):
    n = a.shape[0]
    y, x = np.mgrid[:n, :n].astype(float)
    r2 = (x - 63.5) ** 2 + (y - 63.5) ** 2
    wa = np.exp(-r2 / (2.0 * 18.0 ** 2))
    wb = np.exp(-r2 / (2.0 * 34.0 ** 2))
    aa = nd.gaussian_filter(a, 0.65, mode='nearest') * wa
    bb = nd.gaussian_filter(b, 0.65, mode='nearest') * wb
    aa -= aa.mean()
    bb -= bb.mean()
    C = np.fft.fftshift(
        np.real(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)))
    )
    c = n // 2
    R = 9
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    iy, ix = j + c - R, i + c - R
    p = C[iy, ix]
    dx = dy = 0.0
    qx = C[iy, ix - 1] - 2.0 * p + C[iy, ix + 1]
    qy = C[iy - 1, ix] - 2.0 * p + C[iy + 1, ix]
    if qx < -1e-12:
        dx = 0.5 * (C[iy, ix - 1] - C[iy, ix + 1]) / qx
    if qy < -1e-12:
        dy = 0.5 * (C[iy - 1, ix] - C[iy + 1, ix]) / qy
    return float(ix - c + np.clip(dx, -0.5, 0.5)), \
           float(iy - c + np.clip(dy, -0.5, 0.5))


def _count_peaks(a):
    mx = nd.maximum_filter(a, size=3, mode='nearest')
    ys, xs = np.nonzero((a == mx) & (a > 3.2))
    if len(xs) == 0:
        return 0
    r2 = (xs - 63.5) ** 2 + (ys - 63.5) ** 2
    return int(np.count_nonzero(r2 <= 22.0 ** 2))


def _stage(baseA, baseB, cu, cv, gain, off, sigma, h, quad, iters, cubic):
    sa = nd.gaussian_filter(baseA, sigma, mode='nearest')
    sb = nd.gaussian_filter(baseB, sigma, mode='nearest')
    gx = nd.gaussian_filter(baseB, sigma, order=(0, 1), mode='nearest')
    gy = nd.gaussian_filter(baseB, sigma, order=(1, 0), mode='nearest')

    if cubic:
        csb = nd.spline_filter(sb, order=3, mode='nearest')
        cgx = nd.spline_filter(gx, order=3, mode='nearest')
        cgy = nd.spline_filter(gy, order=3, mode='nearest')

        def samp(arr, yy, xx):
            return nd.map_coordinates(arr, [yy, xx], order=3,
                                      mode='nearest', prefilter=False)
    else:
        def samp(arr, yy, xx):
            return nd.map_coordinates(arr, [yy, xx], order=1, mode='nearest')

    Yf, Xf = np.mgrid[16:112, 16:112].astype(float)
    rr2 = (Xf - 63.5) ** 2 + (Yf - 63.5) ** 2
    Rsup = min(44.0, max(34.0, 2.1 * h))
    keep = rr2 <= Rsup * Rsup
    Xk = Xf[keep]
    Yk = Yf[keep]
    Ak = sa[16:112, 16:112][keep]
    W0 = np.exp(-rr2[keep] / (2.0 * h * h))

    xn = (Xk - 63.5) / 20.0
    yn = (Yk - 63.5) / 20.0
    if quad:
        phi = np.stack([np.ones_like(xn), xn, yn,
                        xn * xn, xn * yn, yn * yn], axis=1)
    else:
        phi = np.stack([np.ones_like(xn), xn, yn], axis=1)
    k = phi.shape[1]
    ones = np.ones_like(Ak)

    cu = np.asarray(cu, float).copy()
    cv = np.asarray(cv, float).copy()
    cu[3:] = 0.0 if not quad else cu[3:]
    cv[3:] = 0.0 if not quad else cv[3:]
    g = float(gain)
    c = float(off)
    floor = 1.0 / (2.0 * np.sqrt(np.pi) * max(sigma, 0.35))

    for it in range(iters):
        U = phi @ cu[:k]
        V = phi @ cv[:k]
        U = np.clip(U, -10.5, 10.5)
        V = np.clip(V, -10.5, 10.5)
        sy = Yk + V
        sx = Xk + U

        bw = samp(csb if cubic else sb, sy, sx)
        bx = samp(cgx if cubic else gx, sy, sx)
        by = samp(cgy if cubic else gy, sy, sx)
        r = bw - g * Ak - c

        if it == 0:
            wr = np.ones_like(r)
        else:
            med = float(np.median(r))
            mad = 1.4826 * float(np.median(np.abs(r - med))) + 1e-12
            rms = float(np.sqrt(np.mean(r * r))) + 1e-12
            sc = max(mad, 1.2 * floor, 0.20 * rms)
            cau = 3.0 * sc
            wr = 1.0 / (1.0 + (r / cau) ** 2)

        W = W0 * wr
        Jx = bx[:, None] * phi
        Jy = by[:, None] * phi
        J = np.concatenate([Jx, Jy, -Ak[:, None], -ones[:, None]], axis=1)

        Jw = J * W[:, None]
        H = J.T @ Jw
        grad = J.T @ (W * r)
        npar = 2 * k + 2
        tr = float(np.trace(H[:2 * k, :2 * k])) + 1e-9
        avg = tr / (2.0 * k)

        Rdiag = np.zeros(npar)
        if quad:
            lq = 0.010 * avg
            ll = 0.0002 * avg
            for j in (1, 2):
                Rdiag[j] = Rdiag[k + j] = ll
            for j in (3, 4, 5):
                Rdiag[j] = Rdiag[k + j] = lq

        H2 = H + np.diag(Rdiag + 1e-6 * avg + 1e-12)
        pvec = np.concatenate([cu[:k], cv[:k], [g, c]])
        rhs = -(grad + Rdiag * pvec)
        try:
            dp = np.linalg.solve(H2, rhs)
        except Exception:
            dp = -grad / (np.diag(H) + 1e-6 * avg + 1e-9)

        dp[:k] = np.clip(dp[:k], -0.8, 0.8)
        dp[k:2 * k] = np.clip(dp[k:2 * k], -0.8, 0.8)
        dp[-2] = np.clip(dp[-2], -0.3, 0.3)
        dp[-1] = np.clip(dp[-1], -1.0, 1.0)

        cu[:k] += dp[:k]
        cv[:k] += dp[k:2 * k]
        g += dp[-2]
        c += dp[-1]
        cu[0] = float(np.clip(cu[0], -9.2, 9.2))
        cv[0] = float(np.clip(cv[0], -9.2, 9.2))
        if k > 1:
            cu[1:k] = np.clip(cu[1:k], -12.0, 12.0)
            cv[1:k] = np.clip(cv[1:k], -12.0, 12.0)
        g = float(np.clip(g, 0.15, 8.0))
        c = float(np.clip(c, -8.0, 8.0))

        if float(np.max(np.abs(dp[:2 * k]))) < 0.0025:
            break

    return cu, cv, g, c


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    u0, v0 = _fft_init(a, b)
    u0 = float(np.clip(u0, -9.0, 9.0))
    v0 = float(np.clip(v0, -9.0, 9.0))

    n22 = _count_peaks(nd.gaussian_filter(a, 0.6, mode='nearest'))
    if n22 >= 35:
        h, quad = 17.0, True
    elif n22 >= 18:
        h, quad = 19.0, True
    elif n22 >= 8:
        h, quad = 23.0, False
    else:
        h, quad = 27.0, False

    cu = np.zeros(6)
    cv = np.zeros(6)
    cu[0], cv[0] = u0, v0
    g, c = 1.0, 0.0

    cu, cv, g, c = _stage(a, b, cu, cv, g, c,
                          sigma=1.55, h=25.0, quad=False, iters=5, cubic=False)
    cu, cv, g, c = _stage(a, b, cu, cv, g, c,
                          sigma=0.85, h=max(20.0, h + 2.0),
                          quad=False, iters=4, cubic=False)
    cu, cv, g, c = _stage(a, b, cu, cv, g, c,
                          sigma=0.42, h=h, quad=quad, iters=5, cubic=True)

    if quad:
        mx2 = 8.25 / 400.0
        u_center = cu[0] + cu[3] * mx2 + cu[5] * mx2
        v_center = cv[0] + cv[3] * mx2 + cv[5] * mx2
    else:
        u_center = cu[0]
        v_center = cv[0]

    return float(np.clip(u_center, -9.0, 9.0)), \
           float(np.clip(v_center, -9.0, 9.0))
