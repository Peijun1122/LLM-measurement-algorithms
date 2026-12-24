import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= np.median(D)
    H = D - nd.gaussian_filter(D, 2.5)
    H = nd.gaussian_filter(H, 0.55)
    H -= np.median(H)
    s = 1.4826 * np.median(np.abs(H)) + 1e-9
    H = H / s
    return np.clip(H, -25.0, 25.0)


def _quad_off(l, m, r):
    l = max(float(l), 0.05)
    m = max(float(m), 0.05)
    r = max(float(r), 0.05)
    d = np.log(l) - 2.0 * np.log(m) + np.log(r)
    if d < -1e-6:
        return float(np.clip(0.5 * (np.log(l) - np.log(r)) / d, -0.55, 0.55))
    d = l - 2.0 * m + r
    if d < -1e-6:
        return float(np.clip(0.5 * (l - r) / d, -0.55, 0.55))
    return 0.0


def _peaks(P, thr=2.5):
    n = P.shape[0]
    mx = nd.maximum_filter(P, size=3)
    ys, xs = np.nonzero((P == mx) & (P > thr))
    pts = []
    for y, x in zip(ys, xs):
        if y < 3 or y >= n - 3 or x < 3 or x >= n - 3:
            continue
        dx = _quad_off(P[y, x - 1], P[y, x], P[y, x + 1])
        dy = _quad_off(P[y - 1, x], P[y, x], P[y + 1, x])
        pts.append((x + dx, y + dy))
    if not pts:
        return np.zeros((0, 2), float)
    return np.asarray(pts, float)


def _shift48(A, B):
    n = A.shape[0]
    m = 48
    k = (n - m) // 2
    a = A[k:k + m, k:k + m]
    b = B[k:k + m, k:k + m]
    w = np.outer(np.hanning(m), np.hanning(m))
    a = (a - a.mean()) * w
    b = (b - b.mean()) * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    h = m // 2
    R = 10
    S = C[h - R:h + R + 1, h - R:h + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _quad_off(S[j, i - 1], S[j, i], S[j, i + 1])
    v = (j - R) + _quad_off(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))


def _fit_affine(pts, disp, md, c=63.5, S=15.0):
    x = (pts[:, 0] - c) / S
    y = (pts[:, 1] - c) / S
    J = np.column_stack((np.ones(len(x)), x, y))
    r2 = (pts[:, 0] - c) ** 2 + (pts[:, 1] - c) ** 2
    wb = np.exp(-r2 / (2.0 * 18.0 * 18.0)) * np.exp(-(md * md) / (2.0 * 1.5 * 1.5))
    cu = np.array([0.0, 0.0, 0.0])
    cv = np.array([0.0, 0.0, 0.0])
    w = wb.copy()
    for _ in range(4):
        M = J.T @ (J * w[:, None]) + np.eye(3) * 1e-6
        ru = J.T @ (w * disp[:, 0])
        rv = J.T @ (w * disp[:, 1])
        cu = np.linalg.solve(M, ru)
        cv = np.linalg.solve(M, rv)
        eu = disp[:, 0] - J @ cu
        ev = disp[:, 1] - J @ cv
        err = np.sqrt(eu * eu + ev * ev)
        med = 1.4826 * np.median(err)
        sc = max(0.35, med)
        w = wb / (1.0 + (err / (2.0 * sc)) ** 2)
    return cu, cv


def _track(PA, PB, pkA, pkB, u0, v0):
    if len(pkA) < 6 or len(pkB) < 6:
        return 0.0, 0.0, 0
    c = 63.5
    d2 = (pkA[:, 0] - c) ** 2 + (pkA[:, 1] - c) ** 2
    pa = pkA[d2 <= 30.0 * 30.0]
    if len(pa) < 8 or len(pkB) < 8:
        return 0.0, 0.0, 0
    cu = np.array([u0, 0.0, 0.0])
    cv = np.array([v0, 0.0, 0.0])
    cnt = 0
    xn = (pa[:, 0] - c) / 15.0
    yn = (pa[:, 1] - c) / 15.0
    if hasattr(np, "column_stack"):
        Jp = np.column_stack((np.ones(len(pa)), xn, yn))
    for gate in (4.2, 2.4, 1.6):
        predx = pa[:, 0] + Jp @ cu
        predy = pa[:, 1] + Jp @ cv
        dx = predx[:, None] - pkB[None, :, 0]
        dy = predy[:, None] - pkB[None, :, 1]
        dd = np.sqrt(dx * dx + dy * dy)
        idx = np.argmin(dd, axis=1)
        md = dd[np.arange(len(pa)), idx]
        ok = md < gate
        cnt = int(np.sum(ok))
        if cnt < 8:
            return 0.0, 0.0, 0
        selidx = idx[ok]
        pts = pa[ok]
        disp = pkB[selidx] - pts
        cu, cv = _fit_affine(pts, disp, md[ok])
    return float(cu[0]), float(cv[0]), cnt


def _lk_one(A, B, u0, v0):
    m = A.shape[0]
    Y, X = np.mgrid[:m, :m].astype(float)
    x = (X - (m - 1) / 2.0) / 10.0
    y = (Y - (m - 1) / 2.0) / 10.0
    r2 = (x * x + y * y) * 100.0
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    for sg, its, s in ((1.2, 5, 7.0), (0.5, 5, 7.0), (0.0, 5, 7.0)):
        a = nd.gaussian_filter(A, sg) if sg else A
        b = nd.gaussian_filter(B, sg) if sg else B
        w0 = np.exp(-r2 / (2.0 * s * s))
        ay, ax = np.gradient(a)
        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy, xx = Y + V, X + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode="nearest")
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a
            ins = (yy >= 0) & (yy <= m - 1) & (xx >= 0) & (xx <= m - 1)
            sc = np.sqrt((w0 * r * r).sum() / (w0.sum() + 1e-12)) + 1e-9
            w = (w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()
            J = np.stack([gx, gx * x, gx * y, gy, gy * x, gy * y], -1).reshape(-1, 6)
            H = J.T @ (J * w[:, None])
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (w * r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break
    return float(p[0]), float(p[3])


def _lk_sym(A, B, u0, v0):
    n = A.shape[0]
    m = 56
    k = (n - m) // 2
    Ac = A[k:k + m, k:k + m]
    Bc = B[k:k + m, k:k + m]
    uf, vf = _lk_one(Ac, Bc, u0, v0)
    ur, vr = _lk_one(Bc, Ac, -u0, -v0)
    return 0.5 * (uf - ur), 0.5 * (vf - vr)


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)
    n = PA.shape[0]

    uab, vab = _shift48(PA, PB)
    uba, vba = _shift48(PB, PA)
    u0 = 0.5 * (uab - uba)
    v0 = 0.5 * (vab - vba)

    pkA = _peaks(PA)
    pkB = _peaks(PB)
    dens = 50.0 * (len(pkA) + len(pkB)) / float(n * n)

    if dens > 6.5:
        u, v = _lk_sym(PA, PB, u0, v0)
        return float(u), float(v)

    uf, vf, nf = _track(PA, PB, pkA, pkB, u0, v0)
    ur, vr, nr = _track(PB, PA, pkB, pkA, -u0, -v0)
    if nf < 10 or nr < 10:
        u, v = _lk_sym(PA, PB, u0, v0)
        return float(u), float(v)

    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = _lk_sym(PA, PB, u0, v0)
    return float(u), float(v)
