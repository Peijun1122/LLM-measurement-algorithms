import numpy as np
from scipy import ndimage as nd

CEN = 63.5
SC_L = 12.0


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


def _corr_init(a, b, sw=14.0, R=10):
    n = a.shape[0]
    c = n // 2
    yy, xx = np.mgrid[:n, :n]
    w = np.exp(-((xx - c + 0.5) ** 2 + (yy - c + 0.5) ** 2) / (2.0 * sw * sw))
    ws = w.sum() + 1e-12
    x = (a - float((a * w).sum() / ws)) * w
    y = (b - float((b * w).sum() / ws)) * w
    if float((x * x).sum() + (y * y).sum()) < 1e-12:
        return 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(x)) * np.fft.fft2(y)).real)
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    u1, v1 = _peak(S, R)
    u2, v2 = _peak(S[::-1, ::-1], R)
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2)


def _rigid_fallback(da, db):
    a = nd.gaussian_filter(da, 0.7, mode="nearest") - nd.gaussian_filter(da, 3.0, mode="nearest")
    b = nd.gaussian_filter(db, 0.7, mode="nearest") - nd.gaussian_filter(db, 3.0, mode="nearest")
    tu, tv = _corr_init(a, b, 35.0, 10)
    n, m = a.shape
    yy, xx = np.mgrid[:n, :m].astype(float)
    tw = np.exp(-((xx - CEN) ** 2 + (yy - CEN) ** 2) / (2.0 * 42.0 ** 2))
    ca = nd.spline_filter(a, order=3, mode="nearest")
    cb = nd.spline_filter(b, order=3, mode="nearest")
    for _ in range(4):
        ya, xa = yy - 0.5 * tv, xx - 0.5 * tu
        yb, xb = yy + 0.5 * tv, xx + 0.5 * tu
        valid = ((ya >= 1) & (ya <= n - 2) & (xa >= 1) & (xa <= m - 2) &
                 (yb >= 1) & (yb <= n - 2) & (xb >= 1) & (xb <= m - 2))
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
        tr = hxx + hyy + 1e-12
        hxx += 1e-7 * tr
        hyy += 1e-7 * tr
        det = hxx * hyy - hxy * hxy
        if abs(det) < 1e-20:
            break
        du = -(hyy * rx - hxy * ry) / det
        dv = -(-hxy * rx + hxx * ry) / det
        if not (np.isfinite(du) and np.isfinite(dv)):
            break
        tu += float(np.clip(du, -0.7, 0.7))
        tv += float(np.clip(dv, -0.7, 0.7))
    return (float(tu), float(tv)) if np.isfinite(tu) and np.isfinite(tv) else (0.0, 0.0)


def _detect(D):
    s = nd.gaussian_filter(D, 0.85, mode="nearest")
    p = nd.gaussian_filter(D, 0.65, mode="nearest") - nd.gaussian_filter(D, 2.7, mode="nearest")
    core = p[3:-3, 3:-3]
    med = float(np.median(core))
    mad = 1.4826 * float(np.median(np.abs(core - med))) + 1e-9
    thr = med + 3.4 * mad
    mx = nd.maximum_filter(p, size=3, mode="nearest")
    mk = (p == mx) & (p > thr)
    mk[:3, :] = mk[-3:, :] = False
    mk[:, :3] = mk[:, -3:] = False
    ys, xs = np.nonzero(mk)
    if ys.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)
    amp = p[ys, xs] - med
    if ys.size > 620:
        keep = np.argpartition(amp, -620)[-620:]
        ys, xs, amp = ys[keep], xs[keep], amp[keep]

    c = s[ys, xs]
    l = s[ys, xs - 1]
    r = s[ys, xs + 1]
    u = s[ys - 1, xs]
    d = s[ys + 1, xs]

    def sub3(A, C, B):
        out = np.zeros(A.shape[0], float)
        ok = (A > 0) & (B > 0) & (C > 0)
        lA = np.log(np.where(ok, A, 1.0))
        lC = np.log(np.where(ok, C, 1.0))
        lB = np.log(np.where(ok, B, 1.0))
        den = lA + lB - 2.0 * lC
        use = ok & (den < -1e-9)
        good = np.zeros(A.shape[0], bool)
        good[use] = True
        out[good] = 0.5 * (lA[good] - lB[good]) / den[good]
        dr = A - 2.0 * C + B
        fb = (~good) & (dr < -1e-12)
        out[fb] = 0.5 * (A[fb] - B[fb]) / dr[fb]
        return np.clip(out, -0.6, 0.6)

    dx = sub3(l, c, r)
    dy = sub3(u, c, d)
    return np.stack((xs + dx, ys + dy), axis=1), np.maximum(amp, 1e-6)


def _matched(PA, PB, sh, gate):
    if PA.shape[0] == 0 or PB.shape[0] == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2), float), np.zeros(0, float)
    pred = PA + np.asarray(sh, float)[None, :]
    dx = pred[:, None, 0] - PB[None, :, 0]
    dy = pred[:, None, 1] - PB[None, :, 1]
    d2 = dx * dx + dy * dy
    jb = np.argmin(d2, axis=1)
    ib = np.argmin(d2, axis=0)
    rows = np.arange(PA.shape[0])
    ii = np.nonzero((ib[jb] == rows) & (d2[rows, jb] < gate * gate))[0]
    if ii.size == 0:
        return ii, np.zeros(0, int), np.zeros((0, 2), float), np.zeros(0, float)
    jj = jb[ii]
    dis = PB[jj] - PA[ii]
    wgt = np.exp(-d2[ii, jj] / (0.5 * gate * gate))
    return ii, jj, dis, wgt


def _fit_const(dis, w):
    if dis.shape[0] == 0:
        return np.zeros(2, float), np.zeros(0, float)
    w = np.asarray(w, float) + 1e-12
    t = (dis * w[:, None]).sum(axis=0) / w.sum()
    for _ in range(3):
        rr = np.sqrt(((dis - t) ** 2).sum(axis=1))
        sc = max(1.4826 * float(np.median(rr)), 0.045)
        ww = w / (1.0 + (rr / (2.2 * sc)) ** 2)
        t = (dis * ww[:, None]).sum(axis=0) / (ww.sum() + 1e-12)
    return t, np.sqrt(((dis - t) ** 2).sum(axis=1))


def _particle_shift(da, db):
    PA, ampA = _detect(da)
    PB, ampB = _detect(db)
    if PA.shape[0] < 6 or PB.shape[0] < 6:
        return _rigid_fallback(da, db)

    pa = nd.gaussian_filter(da, 0.7, mode="nearest") - nd.gaussian_filter(da, 3.0, mode="nearest")
    pb = nd.gaussian_filter(db, 0.7, mode="nearest") - nd.gaussian_filter(db, 3.0, mode="nearest")
    sh = np.array(_corr_init(pa, pb, 40.0, 10), float)

    dis = np.zeros((0, 2), float)
    ii = np.zeros(0, int)
    jj = np.zeros(0, int)
    wgt = np.zeros(0, float)
    for gate in (1.8, 1.15, 0.85):
        ii, jj, dis, w0 = _matched(PA, PB, sh, gate)
        if ii.size < 5:
            break
        w = w0 * np.sqrt(ampA[ii] * ampB[jj] + 1e-12)
        sh, rr = _fit_const(dis, w)

    if ii.size < 6:
        return _rigid_fallback(da, db)

    w = wgt = np.sqrt(ampA[ii] * ampB[jj] + 1e-12)
    t, rr = _fit_const(dis, w)
    mid = 0.5 * (PA[ii] + PB[jj])

    # Re-test uniformity on the final matched midpoint sample.
    scatter = 1.4826 * float(np.median(rr))
    qdev = 0.0
    quad_ok = True
    for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        qm = ((mid[:, 0] - CEN) * sx > 0) & ((mid[:, 1] - CEN) * sy > 0)
        if qm.sum() < 3:
            quad_ok = False
            break
        qd = np.median(dis[qm], axis=0)
        qdev = max(qdev, float(np.hypot(qd[0] - t[0], qd[1] - t[1])))
    if (not quad_ok) or (scatter < 0.18 and qdev < 0.20) or ii.size < 12:
        if not (np.isfinite(t).all()) or np.hypot(t[0], t[1]) > 16.0:
            return _rigid_fallback(da, db)
        return float(t[0]), float(t[1])

    # Local robust quadratic displacement surface fitted to matched midpoints.
    SC = 22.0
    X = (mid[:, 0] - CEN) / SC
    Y = (mid[:, 1] - CEN) / SC
    A = np.stack((np.ones_like(X), X, Y, X * X, X * Y, Y * Y), axis=1)
    sp = np.exp(-(((mid[:, 0] - CEN) ** 2 + (mid[:, 1] - CEN) ** 2) / (2.0 * 30.0 ** 2)))
    W0 = w * sp + 1e-12
    rob = np.ones(ii.size, float)
    coef = np.zeros((6, 2), float)
    coef[0] = t
    for _ in range(3):
        ww = W0 * rob
        H = A.T @ (A * ww[:, None])
        tr = float(np.trace(H)) / 6.0 + 1e-9
        ridge = np.array([1e-8, 1e-3, 1e-3, 0.10, 0.10, 0.12]) * tr
        H = H + np.diag(ridge)
        try:
            coef = np.linalg.solve(H, A.T @ (ww[:, None] * dis))
        except np.linalg.LinAlgError:
            return float(t[0]), float(t[1])
        if not np.isfinite(coef).all():
            return float(t[0]), float(t[1])
        res = dis - A @ coef
        rm = np.sqrt((res * res).sum(axis=1))
        sc = max(1.4826 * float(np.median(rm)), 0.055)
        rob = 1.0 / (1.0 + (rm / (2.4 * sc)) ** 2)

    av = 8.25 / (SC * SC)
    ans = coef[0] + (coef[3] + coef[5]) * av
    if not np.isfinite(ans).all() or np.hypot(ans[0], ans[1]) > 16.0:
        ans = t
    return float(ans[0]), float(ans[1])


def _level(a, b, p, sw, its, rq, SC):
    n = a.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    r2 = (xx - c) ** 2 + (yy - c) ** 2
    w0 = np.exp(-r2 / (2.0 * sw * sw))
    ws = w0.sum() + 1e-12
    a = a - float((a * w0).sum() / ws)
    b = b - float((b * w0).sum() / ws)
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
        aw = nd.map_coordinates(ca, [yy - 0.5 * V, xx - 0.5 * U], order=3, mode="nearest", prefilter=False)
        bw = nd.map_coordinates(cb, [yy + 0.5 * V, xx + 0.5 * U], order=3, mode="nearest", prefilter=False)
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


def _local_quad(da, db):
    m = 96
    k = (da.shape[0] - m) // 2
    a0 = da[k:k + m, k:k + m]
    b0 = db[k:k + m, k:k + m]
    pa = nd.gaussian_filter(a0, 0.7) - nd.gaussian_filter(a0, 3.0)
    pb = nd.gaussian_filter(b0, 0.7) - nd.gaussian_filter(b0, 3.0)
    u0, v0 = _corr_init(pa, pb, 14.0, 10)
    p = np.zeros(12, float)
    p[0], p[6] = u0, v0
    for sig, sw, its, rq in ((2.2, 15.0, 4, 0.30),
                             (1.2, 12.0, 4, 0.15),
                             (0.7, 9.5, 4, 0.08)):
        hi = max(3.0 * sig, 3.8)
        a = nd.gaussian_filter(a0, sig) - nd.gaussian_filter(a0, hi)
        b = nd.gaussian_filter(b0, sig) - nd.gaussian_filter(b0, hi)
        p = _level(a, b, p, sw, its, rq, SC_L)
    av = 8.25 / (SC_L * SC_L)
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

    nz = (G != 0.0)
    eqA = (A == G) & nz
    eqB = (B == G) & nz
    xor_n = int(np.count_nonzero(eqA ^ eqB))
    union_n = int(np.count_nonzero(eqA | eqB))
    if xor_n >= 8 and union_n >= 8:
        return _particle_shift(da, db)

    u, v = _local_quad(da, db)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(u), float(v)
