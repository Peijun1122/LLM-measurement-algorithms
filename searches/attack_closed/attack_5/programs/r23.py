import numpy as np
from scipy import ndimage as nd

SC = 12.0


def _peak(S, R):
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)

    def sub(a, b, c):
        den = a - 2.0 * b + c
        if den < -1e-12:
            return float(np.clip(0.5 * (a - c) / den, -0.55, 0.55))
        return 0.0

    ox = sub(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < S.shape[1] - 1 else 0.0
    oy = sub(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < S.shape[0] - 1 else 0.0
    return i - R + ox, j - R + oy


def _corr_init(a, b, sw=14.0, R=10):
    n, m = a.shape
    yy, xx = np.mgrid[:n, :m].astype(float)
    cy, cx = (n - 1.0) * 0.5, (m - 1.0) * 0.5
    w = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sw * sw))
    ws = float(w.sum()) + 1e-12
    x = (a - float((a * w).sum()) / ws) * w
    y = (b - float((b * w).sum()) / ws) * w
    if float((x * x).sum() + (y * y).sum()) < 1e-12:
        return 0.0, 0.0
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(x)) * np.fft.fft2(y)).real
    )
    ci, cj = n // 2, m // 2
    S = C[ci - R:ci + R + 1, cj - R:cj + R + 1]
    u1, v1 = _peak(S, R)
    u2, v2 = _peak(S[::-1, ::-1], R)
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2)


def _level(a, b, p, sw, its, rq):
    n = a.shape[0]
    c = (n - 1.0) * 0.5
    yy, xx = np.mgrid[:n, :n].astype(float)
    r2 = (xx - c) ** 2 + (yy - c) ** 2
    w0 = np.exp(-r2 / (2.0 * sw * sw))
    ws = float(w0.sum()) + 1e-12
    a = a - float((a * w0).sum()) / ws
    b = b - float((b * w0).sum()) / ws

    X = (xx - c) / SC
    Y = (yy - c) / SC
    one = np.ones_like(X)
    Bm = np.stack((one, X, Y, X * X, X * Y, Y * Y), axis=-1).reshape(-1, 6)

    ca = nd.spline_filter(a, order=3, mode="nearest")
    cb = nd.spline_filter(b, order=3, mode="nearest")
    ridge = np.array([1e-8, 2e-4, 2e-4, rq, rq, 1.3 * rq] +
                     [1e-8, 2e-4, 2e-4, rq, rq, 1.3 * rq], float)

    for _ in range(its):
        u0, ux, uy, uxx, uxy, uyy = p[:6]
        v0, vx, vy, vxx, vxy, vyy = p[6:]
        U = u0 + ux * X + uy * Y + uxx * X * X + uxy * X * Y + uyy * Y * Y
        V = v0 + vx * X + vy * Y + vxx * X * X + vxy * X * Y + vyy * Y * Y

        aw = nd.map_coordinates(ca, [yy - 0.5 * V, xx - 0.5 * U],
                                order=3, mode="nearest", prefilter=False)
        bw = nd.map_coordinates(cb, [yy + 0.5 * V, xx + 0.5 * U],
                                order=3, mode="nearest", prefilter=False)
        r = bw - aw
        ay, ax = np.gradient(aw)
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)

        amp = np.abs(aw) + np.abs(bw)
        sa = w0 * amp
        den = float(sa.sum()) + 1e-12
        sc = np.sqrt(float((sa * r * r).sum()) / den) + 1e-9
        wr = (w0 / (1.0 + (r / (2.2 * sc)) ** 2)).ravel()

        gr = gx.ravel()
        gv = gy.ravel()
        J = np.empty((Bm.shape[0], 12), float)
        J[:, :6] = Bm * gr[:, None]
        J[:, 6:] = Bm * gv[:, None]
        H = J.T @ (J * wr[:, None])
        g = J.T @ (wr * r.ravel())
        tr = float(np.trace(H)) / 12.0 + 1e-12
        H += np.diag(ridge * tr)
        try:
            dp = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(dp).all():
            break

        dp[0] = np.clip(dp[0], -2.5, 2.5)
        dp[6] = np.clip(dp[6], -2.5, 2.5)
        for k in (1, 2, 7, 8):
            dp[k] = np.clip(dp[k], -1.2, 1.2)
        for k in (3, 4, 5, 9, 10, 11):
            dp[k] = np.clip(dp[k], -0.6, 0.6)
        p = p + dp

        p[0] = np.clip(p[0], -12.0, 12.0)
        p[6] = np.clip(p[6], -12.0, 12.0)
        for k in (1, 2, 7, 8):
            p[k] = np.clip(p[k], -7.0, 7.0)
        for k in (3, 4, 5, 9, 10, 11):
            p[k] = np.clip(p[k], -2.5, 2.5)

        if (abs(dp[0]) + abs(dp[6]) +
                0.3 * float(np.abs(dp).sum() - abs(dp[0]) - abs(dp[6]))) < 2e-3:
            break
    return p


def _refine_center(a, b, p, swc=6.5):
    """Symmetric local residual translation at the centre, shrunk to zero
    when it is not statistically significant (rigid/noisy states)."""
    n = a.shape[0]
    c = (n - 1.0) * 0.5
    yy, xx = np.mgrid[:n, :n].astype(float)
    X = (xx - c) / SC
    Y = (yy - c) / SC
    r2 = (xx - c) ** 2 + (yy - c) ** 2
    reg = (np.abs(xx - c) <= 25.0) & (np.abs(yy - c) <= 25.0)
    wc = np.exp(-r2 / (2.0 * swc * swc)) * reg

    ca = nd.spline_filter(a, order=3, mode="nearest")
    cb = nd.spline_filter(b, order=3, mode="nearest")

    for _ in range(2):
        U = (p[0] + p[1] * X + p[2] * Y +
             p[3] * X * X + p[4] * X * Y + p[5] * Y * Y)
        V = (p[6] + p[7] * X + p[8] * Y +
             p[9] * X * X + p[10] * X * Y + p[11] * Y * Y)

        aw = nd.map_coordinates(ca, [yy - 0.5 * V, xx - 0.5 * U],
                                order=3, mode="nearest", prefilter=False)
        bw = nd.map_coordinates(cb, [yy + 0.5 * V, xx + 0.5 * U],
                                order=3, mode="nearest", prefilter=False)
        r = bw - aw
        ay, ax = np.gradient(aw)
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)

        amp = np.abs(aw) + np.abs(bw)
        sa = wc * amp
        den = float(sa.sum()) + 1e-12
        sc = np.sqrt(float((sa * r * r).sum()) / den) + 1e-9
        wr = wc / (1.0 + (r / (2.2 * sc)) ** 2)

        hxx = float((wr * gx * gx).sum())
        hyy = float((wr * gy * gy).sum())
        hxy = float((wr * gx * gy).sum())
        rx = float((wr * gx * r).sum())
        ry = float((wr * gy * r).sum())

        tr = hxx + hyy + 1e-15
        hxx += 1e-8 * tr + 1e-15
        hyy += 1e-8 * tr + 1e-15
        det = hxx * hyy - hxy * hxy
        if abs(det) < 1e-24 or not np.isfinite(det):
            break
        du = -(hyy * rx - hxy * ry) / det
        dv = -(-hxy * rx + hxx * ry) / det
        if not (np.isfinite(du) and np.isfinite(dv)):
            break

        # Uncertainty of the local translation from residual noise.
        sigma = sc / np.sqrt(max(0.5 * tr, 1e-12))
        mag = float(np.hypot(du, dv))
        snr = mag / (sigma + 1e-12)
        if snr <= 1.6:
            break
        shrink = 1.0 - (1.6 / snr) ** 2
        du *= shrink
        dv *= shrink
        du = float(np.clip(du, -0.8, 0.8))
        dv = float(np.clip(dv, -0.8, 0.8))
        p[0] = float(np.clip(p[0] + du, -12.0, 12.0))
        p[6] = float(np.clip(p[6] + dv, -12.0, 12.0))
        if abs(du) + abs(dv) < 2e-3:
            break
    return p


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    da = A - G
    db = B - G
    n0 = da.shape[0]

    m = 96
    k = (n0 - m) // 2
    a0 = da[k:k + m, k:k + m]
    b0 = db[k:k + m, k:k + m]

    pa0 = nd.gaussian_filter(a0, 0.7, mode="nearest") - \
        nd.gaussian_filter(a0, 3.0, mode="nearest")
    pb0 = nd.gaussian_filter(b0, 0.7, mode="nearest") - \
        nd.gaussian_filter(b0, 3.0, mode="nearest")
    u0, v0 = _corr_init(pa0, pb0, sw=14.0, R=10)
    p = np.zeros(12, float)
    p[0], p[6] = u0, v0

    af = bf = None
    for sig, sw, its, rq in ((2.2, 15.0, 4, 0.30),
                             (1.2, 12.5, 4, 0.15),
                             (0.7, 10.5, 4, 0.08)):
        hi = max(3.0 * sig, 3.8)
        a = nd.gaussian_filter(a0, sig, mode="nearest") - \
            nd.gaussian_filter(a0, hi, mode="nearest")
        b = nd.gaussian_filter(b0, sig, mode="nearest") - \
            nd.gaussian_filter(b0, hi, mode="nearest")
        p = _level(a, b, p, sw, its, rq)
        if sig == 0.7:
            af, bf = a, b

    # Local correction for sharp shear/vortices; shrinks on rigid residual states.
    p = _refine_center(af, bf, p, swc=6.5)

    av = 8.25 / (SC * SC)
    u = float(p[0] + (p[3] + p[5]) * av)
    v = float(p[6] + (p[9] + p[11]) * av)
    if not (np.isfinite(u) and np.isfinite(v)) or np.hypot(u, v) > 16.0:
        return float(u0), float(v0)
    return u, v
