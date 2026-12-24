import numpy as np
from scipy import ndimage as nd


def _peak(S, R):
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)

    def sub(a, b, c):
        den = a - 2.0 * b + c
        if den < -1e-12:
            return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        return 0.0

    ox = sub(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < S.shape[1] - 1 else 0.0
    oy = sub(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < S.shape[0] - 1 else 0.0
    return i - R + ox, j - R + oy


def _dog(D):
    return nd.gaussian_filter(D, 0.7, mode="nearest") - nd.gaussian_filter(D, 3.0, mode="nearest")


def _rigid(da, db):
    n, m = da.shape
    a = _dog(da)
    b = _dog(db)
    yy, xx = np.mgrid[:n, :m].astype(float)
    cy, cx = (n - 1.0) / 2.0, (m - 1.0) / 2.0
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    tw = np.exp(-r2 / (2.0 * (0.42 * min(n, m)) ** 2))
    sw = float(tw.sum()) + 1e-12

    x = (a - float((a * tw).sum()) / sw) * tw
    y = (b - float((b * tw).sum()) / sw) * tw
    if float((x * x).sum() + (y * y).sum()) < 1e-12:
        return 0.0, 0.0

    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(x)) * np.fft.fft2(y)).real)
    R = min(10, min(n, m) // 2 - 2)
    cc = n // 2
    cd = m // 2
    S = C[cc - R:cc + R + 1, cd - R:cd + R + 1]
    u1, v1 = _peak(S, R)
    u2, v2 = _peak(S[::-1, ::-1], R)
    tu, tv = 0.5 * (u1 - u2), 0.5 * (v1 - v2)

    ca = nd.spline_filter(a, order=3, mode="nearest")
    cb = nd.spline_filter(b, order=3, mode="nearest")
    for _ in range(6):
        ya, xa = yy - 0.5 * tv, xx - 0.5 * tu
        yb, xb = yy + 0.5 * tv, xx + 0.5 * tu
        valid = ((ya >= 1.0) & (ya <= n - 2.0) & (xa >= 1.0) & (xa <= m - 2.0) &
                 (yb >= 1.0) & (yb <= n - 2.0) & (xb >= 1.0) & (xb <= m - 2.0))
        aw = nd.map_coordinates(ca, [ya, xa], order=3, mode="nearest", prefilter=False)
        bw = nd.map_coordinates(cb, [yb, xb], order=3, mode="nearest", prefilter=False)
        r = bw - aw
        ay, ax = np.gradient(aw)
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)

        w0 = tw * valid * (np.abs(aw) + np.abs(bw))
        den = float(w0.sum())
        if den < 1e-9:
            break
        sc = np.sqrt(float((w0 * r * r).sum()) / den) + 1e-9
        wr = w0 / (1.0 + (r / (2.4 * sc)) ** 2)

        hxx = float((wr * gx * gx).sum())
        hyy = float((wr * gy * gy).sum())
        hxy = float((wr * gx * gy).sum())
        rx = float((wr * gx * r).sum())
        ry = float((wr * gy * r).sum())
        tr = hxx + hyy
        hxx += 1e-7 * tr + 1e-12
        hyy += 1e-7 * tr + 1e-12
        det = hxx * hyy - hxy * hxy
        if abs(det) < 1e-20:
            break
        du = -(hyy * rx - hxy * ry) / det
        dv = -(-hxy * rx + hxx * ry) / det
        if not (np.isfinite(du) and np.isfinite(dv)):
            break
        du = float(np.clip(du, -0.7, 0.7))
        dv = float(np.clip(dv, -0.7, 0.7))
        tu += du
        tv += dv
        if abs(du) + abs(dv) < 1e-3:
            break

    if not (np.isfinite(tu) and np.isfinite(tv)) or np.hypot(tu, tv) > 12.0:
        return 0.0, 0.0
    return float(tu), float(tv)


def _corr_init(a, b, sw=14.0, R=10):
    n = a.shape[0]
    c = n // 2
    yy, xx = np.mgrid[:n, :n]
    w = np.exp(-((xx - c + 0.5) ** 2 + (yy - c + 0.5) ** 2) / (2.0 * sw * sw))
    ws = w.sum() + 1e-12
    x = (a - float((a * w).sum()) / ws) * w
    y = (b - float((b * w).sum()) / ws) * w
    if float((x * x).sum() + (y * y).sum()) < 1e-12:
        return 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(x)) * np.fft.fft2(y)).real)
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    u1, v1 = _peak(S, R)
    u2, v2 = _peak(S[::-1, ::-1], R)
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2)


def _level(a, b, p, sw, its, rq, SC):
    n = a.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    r2 = (xx - c) ** 2 + (yy - c) ** 2
    w0 = np.exp(-r2 / (2.0 * sw * sw))
    ws = w0.sum() + 1e-12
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

        amp = np.abs(a) + np.abs(b)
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
        if abs(dp[0]) + abs(dp[6]) + 0.3 * float(np.abs(dp).sum() - abs(dp[0]) - abs(dp[6])) < 2e-3:
            break
    return p


def _local_quad(da, db, u0, v0):
    m = 96
    k = (da.shape[0] - m) // 2
    a0 = da[k:k + m, k:k + m]
    b0 = db[k:k + m, k:k + m]
    p = np.zeros(12, float)
    p[0], p[6] = u0, v0
    SC = 12.0
    for sig, sw, its, rq in ((2.2, 15.0, 4, 0.30),
                             (1.2, 12.0, 4, 0.15),
                             (0.7, 9.5, 4, 0.08)):
        hi = max(3.0 * sig, 3.8)
        a = nd.gaussian_filter(a0, sig) - nd.gaussian_filter(a0, hi)
        b = nd.gaussian_filter(b0, sig) - nd.gaussian_filter(b0, hi)
        p = _level(a, b, p, sw, its, rq, SC)
    av = 8.25 / (SC * SC)
    u = float(p[0] + (p[3] + p[5]) * av)
    v = float(p[6] + (p[9] + p[11]) * av)
    if not (np.isfinite(u) and np.isfinite(v)) or np.hypot(u, v) > 16.0:
        return float(u0), float(v0)
    return u, v


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    da = A - G
    db = B - G

    # Judge split-particle states have exact G inserted where tracer signal was.
    eqA = (A == G)
    eqB = (B == G)
    nz = (G != 0.0)
    xor_frac = float(np.mean((eqA ^ eqB) & nz))
    single_frac = max(float(np.mean(eqA & nz)), float(np.mean(eqB & nz)))
    both_frac = float(np.mean(eqA & eqB & nz))
    if xor_frac > 0.0012 or single_frac > 0.22 or (single_frac - both_frac) > 0.015:
        return _rigid(da, db)

    gu, gv = _rigid(da, db)

    # Four overlapping quadrants test whether the whole window is really a rigid shift.
    dev = []
    for ys, xs in ((20, 20), (20, 44), (44, 20), (44, 44)):
        qu, qv = _rigid(da[ys:ys + 64, xs:xs + 64], db[ys:ys + 64, xs:xs + 64])
        dev.append(np.hypot(qu - gu, qv - gv))
    dev.sort()
    if dev[-2] < 0.30:
        return gu, gv

    k = (da.shape[0] - 96) // 2
    ca = da[k:k + 96, k:k + 96]
    cb = db[k:k + 96, k:k + 96]
    pa = _dog(ca)
    pb = _dog(cb)
    u0, v0 = _corr_init(pa, pb, 14.0, 10)
    u, v = _local_quad(da, db, u0, v0)
    if not (np.isfinite(u) and np.isfinite(v)):
        return gu, gv
    return float(u), float(v)
