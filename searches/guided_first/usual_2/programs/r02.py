import numpy as np
from scipy import ndimage as nd


def _subpix(C, R=12):
    n = C.shape[0]
    z = n // 2
    S = C[z - R:z + R + 1, z - R:z + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j = z - R + jj
    i = z - R + ii

    def off(a, b, c):
        v = np.array([a, b, c], float)
        q = np.log(np.maximum(v, 1e-12)) if np.all(v > 0) else v
        den = q[0] - 2.0 * q[1] + q[2]
        if abs(den) < 1e-10 or not np.isfinite(den):
            return 0.0
        o = 0.5 * (q[0] - q[2]) / den
        return float(np.clip(o, -0.5, 0.5)) if np.isfinite(o) else 0.0

    ox = off(C[j, i - 1], C[j, i], C[j, i + 1])
    oy = off(C[j - 1, i], C[j, i], C[j + 1, i])
    return float(i - z + ox), float(j - z + oy)


def _initial(sa, sb):
    n = sa.shape[0]
    y, x = np.mgrid[:n, :n]
    c = (n - 1) / 2.0
    g = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2.0 * 22.0 ** 2))
    a = sa - (sa * g).sum() / (g.sum() + 1e-12)
    b = sb - (sb * g).sum() / (g.sum() + 1e-12)
    a = a * g
    b = b * g
    FA = np.fft.fft2(a)
    FB = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(FA) * FB).real)
    u, v = _subpix(C, 12)
    return u, v


def _poly(x, y):
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    sa_full = A - G
    sb_full = B - G

    # Remove residual illumination and slowly varying background.
    sa_full = sa_full - nd.gaussian_filter(sa_full, 5.0)
    sb_full = sb_full - nd.gaussian_filter(sb_full, 5.0)

    x0, x1 = 16, 112
    sa = sa_full[x0:x1, x0:x1]
    sb = sb_full[x0:x1, x0:x1]
    n = sa.shape[0]

    u_init, v_init = _initial(sa, sb)
    u_init = float(np.clip(u_init, -10.0, 10.0))
    v_init = float(np.clip(v_init, -10.0, 10.0))

    YL, XL = np.mgrid[:n, :n].astype(float)
    XG = XL + x0
    YG = YL + x0
    SC = 24.0
    xn = (XG - 63.5) / SC
    yn = (YG - 63.5) / SC
    Bpix = _poly(xn.ravel(), yn.ravel())

    r2 = (XG - 63.5) ** 2 + (YG - 63.5) ** 2
    spatial = np.exp(-r2 / (2.0 * 20.0 ** 2)).ravel()

    p = np.zeros(12, float)
    p[0] = u_init
    p[6] = v_init

    wsum = spatial.sum() + 1e-12
    schedules = ((2.0, 1, 6), (1.0, 1, 6), (0.5, 1, 6), (0.0, 3, 4))

    for sigma, order, iters in schedules:
        if sigma > 0:
            a = nd.gaussian_filter(sa, sigma)
            b = nd.gaussian_filter(sb, sigma)
        else:
            a = sa
            b = sb

        ay, ax = np.gradient(a)

        for _ in range(iters):
            xx = xn.ravel()
            yy = yn.ravel()
            U = Bpix @ p[:6]
            V = Bpix @ p[6:]
            U = np.clip(U, -11.0, 11.0)
            V = np.clip(V, -11.0, 11.0)

            cy = yy + V
            cx = xx + U
            inside = (cy > 1) & (cy < n - 2) & (cx > 1) & (cx < n - 2)
            bw = nd.map_coordinates(b, [cy + 0.0, cx + 0.0], order=order, mode='nearest')
            byw, bxw = np.gradient(bw.reshape(n, n))
            gx = 0.5 * (ax.ravel() + bxw.ravel())
            gy = 0.5 * (ay.ravel() + byw.ravel())

            r = bw - a.ravel()
            sc = np.sqrt(np.sum(spatial * r * r) / wsum) + 1e-7
            robust = 1.0 / (1.0 + (r / (3.0 * sc)) ** 2)
            wt = spatial * robust * inside
            wt *= (np.abs(wt) > 1e-9)

            Jg = np.column_stack([gx[:, None] * Bpix, gy[:, None] * Bpix])
            sw = np.sqrt(np.maximum(wt, 0.0))
            Jw = Jg * sw[:, None]
            rw = r * sw

            H = Jw.T @ Jw
            rhs = -(Jw.T @ rw)
            tr = np.trace(H)
            H += np.eye(12) * (1e-5 * tr + 1e-10)
            dp = np.linalg.solve(H, rhs)

            dp[0] = np.clip(dp[0], -1.5, 1.5)
            dp[6] = np.clip(dp[6], -1.5, 1.5)
            inds = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
            dp[inds] = np.clip(dp[inds], -1.5, 1.5)

            p += dp
            if abs(dp[0]) + abs(dp[6]) < 2e-3 and np.max(np.abs(dp[inds])) < 1e-2:
                break

    # Exact average of the fitted field on the central 10x10 pixels.
    yy, xx = np.mgrid[59:69, 59:69]
    xn_t = (xx.astype(float) - 63.5) / SC
    yn_t = (yy.astype(float) - 63.5) / SC
    Bt = _poly(xn_t.ravel(), yn_t.ravel())
    u = float(np.mean(Bt @ p[:6]))
    v = float(np.mean(Bt @ p[6:]))
    return u, v
