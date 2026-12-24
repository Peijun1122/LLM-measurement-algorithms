import numpy as np
from scipy import ndimage as nd


def _peak(C, R=10):
    n = C.shape[0]
    z = n // 2
    S = C[z - R:z + R + 1, z - R:z + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j, i = z - R + jj, z - R + ii

    def off(a, b, c):
        v = np.array([a, b, c], float)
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

    sa = A - G
    sb = B - G
    a0 = nd.gaussian_filter(sa, 0.70) - nd.gaussian_filter(sa, 4.5)
    b0 = nd.gaussian_filter(sb, 0.70) - nd.gaussian_filter(sb, 4.5)

    k = 16
    nc = 96
    a = a0[k:k + nc, k:k + nc].copy()
    b = b0[k:k + nc, k:k + nc].copy()

    Y, X = np.mgrid[:nc, :nc].astype(float)
    c = (nc - 1) / 2.0
    rx = X - c
    ry = Y - c
    r2 = rx * rx + ry * ry
    Xf = X.ravel()
    Yf = Y.ravel()

    # Central-windowed phase correlation, several spectral regularisations.
    wp = np.exp(-r2 / (2.0 * 15.0 ** 2))
    swp = wp.sum() + 1e-12
    am = float((wp * a).sum() / swp)
    bm = float((wp * b).sum() / swp)
    aw = wp * (a - am)
    bw0 = wp * (b - bm)
    P = np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw0)
    mag = np.abs(P)
    mm = float(mag.mean()) + 1e-15

    cand = [(0.0, 0.0)]
    for reg in (0.02, 0.15, 0.8, 25.0):
        C = np.fft.fftshift(np.fft.ifft2(P / (mag + reg * mm)).real)
        u, v = _peak(C, 10)
        cand.append((float(np.clip(u, -9.5, 9.5)),
                     float(np.clip(v, -9.5, 9.5))))

    # Select the phase candidate using a central weighted ZNCC.
    wsc = np.exp(-r2 / (2.0 * 17.0 ** 2))
    wscf = wsc.ravel()
    swsc = wscf.sum() + 1e-12
    af0 = a.ravel()
    da = af0 - float(np.dot(wscf, af0) / swsc)
    var_a = float(np.dot(wscf, da * da)) + 1e-12

    best_u, best_v, best_s = 0.0, 0.0, -2.0
    for u, v in cand:
        bw = nd.map_coordinates(b, [Y + v, X + u], order=1,
                                mode='nearest').ravel()
        db = bw - float(np.dot(wscf, bw) / swsc)
        vb = float(np.dot(wscf, db * db))
        if vb > 1e-14:
            s = float(np.dot(wscf, da * db)) / np.sqrt(var_a * vb + 1e-12)
        else:
            s = -1.0
        if s > best_s:
            best_s, best_u, best_v = s, u, v

    # Quadratic displacement basis, coordinates centred on (63.5, 63.5).
    SC = 26.0
    gxcoord = (X + k - 63.5) / SC
    gycoord = (Y + k - 63.5) / SC
    one = np.ones_like(gxcoord)
    B6 = np.stack([
        one, gxcoord, gycoord,
        gxcoord * gxcoord, gxcoord * gycoord, gycoord * gycoord
    ], axis=-1).reshape(-1, 6)

    wsp = np.exp(-r2 / (2.0 * 18.0 ** 2))
    wspf = wsp.ravel()

    # p[:6] = u field coefficients, p[6:12] = v field coefficients.
    p = np.zeros(12, float)
    p[0] = best_u
    p[6] = best_v

    schedules = ((1.5, 2), (0.75, 2), (0.30, 2), (0.0, 3))
    reg_shape = np.array([
        1e-6, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2,
        1e-6, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2,
        1e-6
    ], float)

    for sigma, iters in schedules:
        if sigma > 0:
            ac = nd.gaussian_filter(a, sigma)
            bc = nd.gaussian_filter(b, sigma)
        else:
            ac = a
            bc = b

        af = ac.ravel()
        ay, ax = np.gradient(ac)
        axf = ax.ravel()
        ayf = ay.ravel()
        bspl = nd.spline_filter(bc, order=3, mode='nearest')

        for _ in range(iters):
            U = B6 @ p[:6]
            V = B6 @ p[6:]
            Uc = np.clip(U, -10.5, 10.5)
            Vc = np.clip(V, -10.5, 10.5)
            cx = Xf + Uc
            cy = Yf + Vc
            inside = ((cx > 1.5) & (cx < nc - 2.5) &
                      (cy > 1.5) & (cy < nc - 2.5))

            bwarp = nd.map_coordinates(
                bspl,
                [cy.reshape(nc, nc), cx.reshape(nc, nc)],
                order=3, mode='nearest', prefilter=False
            ).ravel()

            byw, bxw = np.gradient(bwarp.reshape(nc, nc))
            ddx = 0.5 * (axf + bxw.ravel())
            ddy = 0.5 * (ayf + byw.ravel())

            r = bwarp - af
            base = wspf * inside
            denom = float(base.sum()) + 1e-12
            sc = np.sqrt(float(np.dot(base, r * r)) / denom) + 1e-7
            wt = base / (1.0 + (r / (2.8 * sc)) ** 2)

            swt = np.sqrt(np.maximum(wt, 0.0))
            J = np.empty((nc * nc, 13), float)
            J[:, :6] = ddx[:, None] * B6
            J[:, 6:12] = ddy[:, None] * B6
            J[:, 12] = 1.0

            Jw = J * swt[:, None]
            rw = r * swt
            H = Jw.T @ Jw
            rhs = -(Jw.T @ rw)
            tr = float(np.trace(H)) + 1e-12
            H += np.diag(reg_shape * tr + 1e-11)

            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            lc = 0.9 if sigma > 0 else 0.55
            ls = 0.7 if sigma > 0 else 0.4
            dp[0] = np.clip(dp[0], -lc, lc)
            dp[6] = np.clip(dp[6], -lc, lc)
            idx = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
            dp[idx] = np.clip(dp[idx], -ls, ls)

            p += dp[:12]
            p[0] = np.clip(p[0], -9.0, 9.0)
            p[6] = np.clip(p[6], -9.0, 9.0)
            p[idx] = np.clip(p[idx], -8.0, 8.0)

            if (abs(dp[0]) + abs(dp[6]) < 1.5e-3 and
                    np.max(np.abs(dp[idx])) < 8e-3):
                break

    # Validate the final warped match; otherwise fall back to the best global shift.
    U = np.clip(B6 @ p[:6], -10.5, 10.5)
    V = np.clip(B6 @ p[6:], -10.5, 10.5)
    bwf = nd.map_coordinates(
        b,
        [(Yf + V).reshape(nc, nc), (Xf + U).reshape(nc, nc)],
        order=1, mode='nearest'
    ).ravel()
    db = bwf - float(np.dot(wscf, bwf) / swsc)
    vb = float(np.dot(wscf, db * db))
    if vb > 1e-14:
        final_s = float(np.dot(wscf, da * db)) / np.sqrt(var_a * vb + 1e-12)
    else:
        final_s = -1.0

    if (not np.isfinite(final_s)) or final_s + 0.004 < best_s:
        return float(best_u), float(best_v)

    # Exact mean of the quadratic field over pixels 59..68 in both directions.
    var10 = 8.25 / (SC * SC)
    u_mean = p[0] + (p[3] + p[5]) * var10
    v_mean = p[6] + (p[9] + p[11]) * var10
    if not (np.isfinite(u_mean) and np.isfinite(v_mean)):
        return float(best_u), float(best_v)
    return float(np.clip(u_mean, -9.0, 9.0)), float(np.clip(v_mean, -9.0, 9.0))
