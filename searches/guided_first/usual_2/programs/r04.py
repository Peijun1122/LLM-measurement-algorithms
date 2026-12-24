import numpy as np
from scipy import ndimage as nd


def _peak(C, R=10):
    n = C.shape[0]
    z = n // 2
    S = C[z - R:z + R + 1, z - R:z + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j, i = z - R + jj, z - R + ii

    def off(l, c, r):
        v = np.array([l, c, r], float)
        q = np.log(v) if np.all(v > 1e-12) else v
        den = q[0] - 2.0 * q[1] + q[2]
        if abs(den) < 1e-12 or not np.isfinite(den):
            return 0.0
        o = 0.5 * (q[0] - q[2]) / den
        return float(np.clip(o, -0.5, 0.5)) if np.isfinite(o) else 0.0

    ox = off(C[j, max(i - 1, 0)], C[j, i], C[j, min(i + 1, n - 1)])
    oy = off(C[max(j - 1, 0), i], C[j, i], C[min(j + 1, n - 1), i])
    return float(i - z + ox), float(j - z + oy)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    sa = A - G
    sb = B - G
    a0 = nd.gaussian_filter(sa, 0.65) - nd.gaussian_filter(sa, 4.0)
    b0 = nd.gaussian_filter(sb, 0.65) - nd.gaussian_filter(sb, 4.0)

    Y, X = np.mgrid[:n, :n].astype(float)
    Xf = X.ravel()
    Yf = Y.ravel()
    c0 = (n - 1) / 2.0
    xr = X - c0
    yr = Y - c0
    r2 = xr * xr + yr * yr

    # Phase-correlation candidates, using a moderately broad central taper.
    wp = np.exp(-r2 / (2.0 * 15.0 ** 2))
    swp = wp.sum() + 1e-12
    aw = wp * (a0 - (wp * a0).sum() / swp)
    bw0 = b0 - (wp * b0).sum() / swp
    P = np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw0)
    mag = np.abs(P)
    mm = mag.mean() + 1e-15
    cand = [(0.0, 0.0)]
    for reg in (0.02, 0.15, 0.8, 25.0):
        C = np.fft.fftshift(np.fft.ifft2(P / (mag + reg * mm)).real)
        u, v = _peak(C, 10)
        cand.append((float(np.clip(u, -9.5, 9.5)),
                     float(np.clip(v, -9.5, 9.5))))

    # Spatial weight for registration and for selecting the initial displacement.
    wsp = np.exp(-r2 / (2.0 * 16.5 ** 2))
    wspf = wsp.ravel()
    swsp = wspf.sum() + 1e-12
    af0 = a0.ravel()
    mean_a = float(np.dot(wspf, af0) / swsp)
    da0 = af0 - mean_a
    var_a = float(np.dot(wspf, da0 * da0)) + 1e-12

    bs_init = nd.spline_filter(b0, order=3, mode='nearest')
    best_u, best_v, best_s = 0.0, 0.0, -2.0
    for u, v in cand:
        bw = nd.map_coordinates(bs_init, [Y + v, X + u], order=3,
                                prefilter=False, mode='nearest').ravel()
        bm = float(np.dot(wspf, bw) / swsp)
        db = bw - bm
        vb = float(np.dot(wspf, db * db))
        s = float(np.dot(wspf, da0 * db)) / np.sqrt(var_a * vb + 1e-12) if vb > 1e-12 else -1.0
        if s > best_s:
            best_s, best_u, best_v = s, u, v

    # Displacement field: u = p0 + p1*xn + p2*yn, v = p3 + p4*xn + p5*yn.
    SC = 16.0
    xn = xr / SC
    yn = yr / SC
    F3 = np.column_stack([np.ones(n * n), xn.ravel(), yn.ravel()])
    p = np.array([best_u, 0.0, 0.0, best_v, 0.0, 0.0], float)

    schedules = ((1.8, 3), (0.9, 3), (0.35, 3), (0.0, 4))
    for sigma, iters in schedules:
        if sigma > 0:
            a = nd.gaussian_filter(a0, sigma)
            b = nd.gaussian_filter(b0, sigma)
        else:
            a = a0
            b = b0
        af = a.ravel()
        bs = nd.spline_filter(b, order=3, mode='nearest')

        for _ in range(iters):
            U = F3 @ p[:3]
            V = F3 @ p[3:]
            cx = Xf + U
            cy = Yf + V
            bw = nd.map_coordinates(bs, [cy.reshape(n, n), cx.reshape(n, n)],
                                    order=3, prefilter=False,
                                    mode='nearest').ravel()
            inside = ((cx > 1.0) & (cx < n - 2.0) &
                      (cy > 1.0) & (cy < n - 2.0))
            mask = wspf * inside
            r = bw - af
            denom = float(np.dot(mask, mask)) + 1e-12
            sc = np.sqrt(float(np.dot(mask, r * r)) / denom) + 1e-8
            rob = 1.0 / (1.0 + (r / (2.8 * sc)) ** 2)
            wt = mask * rob

            byw, bxw = np.gradient(bw.reshape(n, n))
            gx = bxw.ravel()
            gy = byw.ravel()
            J = np.column_stack([gx * F3, gy * F3])
            sw = np.sqrt(np.maximum(wt, 0.0))
            Jw = J * sw[:, None]
            rw = r * sw
            H = Jw.T @ Jw
            rhs = -(Jw.T @ rw)

            tr = float(np.trace(H)) + 1e-12
            reg = np.array([1e-5, 1.8e-3, 1.8e-3,
                            1e-5, 1.8e-3, 1.8e-3]) * tr
            H += np.diag(reg + 1e-11)
            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break

            lim_c = 1.1 if sigma > 0 else 0.7
            dp[0] = np.clip(dp[0], -lim_c, lim_c)
            dp[3] = np.clip(dp[3], -lim_c, lim_c)
            for k in (1, 2, 4, 5):
                dp[k] = np.clip(dp[k], -0.9, 0.9)
            p += dp
            p[0] = np.clip(p[0], -9.5, 9.5)
            p[3] = np.clip(p[3], -9.5, 9.5)
            for k in (1, 2, 4, 5):
                p[k] = np.clip(p[k], -6.0, 6.0)

            if (abs(dp[0]) + abs(dp[3]) < 1.5e-3 and
                    np.max(np.abs(dp[[1, 2, 4, 5]])) < 8e-3):
                break

    # The central 10x10 pixels are symmetric about (63.5, 63.5),
    # so the mean of the affine displacement field is its constant term.
    return float(p[0]), float(p[3])
