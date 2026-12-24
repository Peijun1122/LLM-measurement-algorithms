import numpy as np
from scipy import ndimage as nd
from scipy.optimize import linear_sum_assignment

_C = 63.5


def _p3(l, m, r):
    d = l - 2.0 * m + r
    return 0.0 if d >= 0.0 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(X, G):
    R = np.asarray(X, float) - np.asarray(G, float)
    F = nd.gaussian_filter(R, 0.75) - nd.gaussian_filter(R, 3.0)
    return F


def _points(F):
    n = F.shape[0]
    med = np.median(F)
    sig = 1.4826 * np.median(np.abs(F - med)) + 1e-9
    mx = nd.maximum_filter(F, size=3, mode='nearest')
    ys, xs = np.where((F == mx) & (F > med + 2.6 * sig))
    pts = []
    for y, x in zip(ys, xs):
        if y < 3 or x < 3 or y >= n - 3 or x >= n - 3:
            continue
        P = F[y - 2:y + 3, x - 2:x + 3]
        peak = F[y, x]
        W = np.maximum(P - 0.08 * peak, 0.0)
        s = W.sum()
        if s <= 0.0:
            continue
        g = np.arange(-2, 3, dtype=float)
        gx, gy = np.meshgrid(g, g)
        px = x + (W * gx).sum() / s
        py = y + (W * gy).sum() / s
        pts.append((float(px), float(py), float(peak / sig)))
    if not pts:
        return np.zeros((0, 3), float)
    return np.asarray(pts, float)


def _corr_init(FA, FB):
    n = FA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - _C) ** 2 + (Y - _C) ** 2) / (2.0 * 22.0 ** 2))
    a = FA * w
    b = FB * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    mid = n // 2
    R = 9
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    rr, cc = mid - R + j, mid - R + i
    du = float(cc - mid)
    dv = float(rr - mid)
    if 1 <= cc < n - 1:
        du += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        dv += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(np.clip(du, -9.0, 9.0)), float(np.clip(dv, -9.0, 9.0))


def _fit_affine(ax, ay, dx, dy):
    m = len(ax)
    if m == 0:
        return None
    X = ax - _C
    Y = ay - _C
    Phi = np.column_stack([np.ones(m), X / 20.0, Y / 20.0])
    D = np.column_stack([dx, dy])
    wsp = np.exp(-(X * X + Y * Y) / (2.0 * 26.0 ** 2))
    if m < 4:
        sw = wsp.sum() + 1e-12
        C = np.zeros((3, 2), float)
        C[0] = (wsp[:, None] * D).sum(axis=0) / sw
        return C
    W = wsp.copy()
    H = Phi.T @ (Phi * W[:, None]) + np.eye(3) * 1e-8
    C = np.linalg.solve(H, Phi.T @ (W[:, None] * D))
    for _ in range(4):
        R = D - Phi @ C
        rn = np.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2)
        sc = max(0.06, 1.4826 * np.median(rn))
        wr = 1.0 / (1.0 + (rn / (2.5 * sc)) ** 2)
        W = wsp * wr
        sw = W.sum() + 1e-12
        reg = np.array([1e-9, 1e-6 * sw, 1e-6 * sw])
        H = Phi.T @ (Phi * W[:, None]) + np.diag(reg)
        C = np.linalg.solve(H, Phi.T @ (W[:, None] * D))
    return C


def _track(PA, PB, u0, v0):
    if len(PA) == 0 or len(PB) == 0:
        return None, None
    ra = np.hypot(PA[:, 0] - _C, PA[:, 1] - _C)
    rb = np.hypot(PB[:, 0] - _C, PB[:, 1] - _C)
    A = PA[ra < 38.0]
    B = PB[rb < 38.0]
    if len(A) < 4 or len(B) < 4:
        return None, None
    coef = np.zeros((3, 2), float)
    coef[0, 0] = u0
    coef[0, 1] = v0
    matched = None
    for maxd in (6.5, 4.2, 2.9):
        X = (A[:, 0] - _C) / 20.0
        Y = (A[:, 1] - _C) / 20.0
        Phi = np.column_stack([np.ones(len(A)), X, Y])
        pred = A[:, :2] + Phi @ coef
        C = ((pred[:, 0:1] - B[None, :, 0]) ** 2 +
             (pred[:, 1:2] - B[None, :, 1]) ** 2)
        rows, cols = linear_sum_assignment(C)
        ok = C[rows, cols] < maxd * maxd
        if ok.sum() < 4:
            return None, None
        rows, cols = rows[ok], cols[ok]
        pa = A[rows]
        pb = B[cols]
        dx = pb[:, 0] - pa[:, 0]
        dy = pb[:, 1] - pa[:, 1]
        coef = _fit_affine(pa[:, 0], pa[:, 1], dx, dy)
        if coef is None:
            return None, None
        matched = (pa[:, 0], pa[:, 1], dx, dy)
    return coef, matched


def _local_estimate(coef, matched):
    if matched is None:
        return None
    ax, ay, dx, dy = matched
    X = ax - _C
    Y = ay - _C
    rr = np.hypot(X, Y)
    Phi3 = np.column_stack([np.ones(len(ax)), X / 20.0, Y / 20.0])
    pred0 = Phi3 @ coef
    res0 = np.sqrt((dx - pred0[:, 0]) ** 2 + (dy - pred0[:, 1]) ** 2)
    good = res0 < 2.2
    if good.sum() >= 5:
        ax, ay, dx, dy = ax[good], ay[good], dx[good], dy[good]
        X, Y, rr = X[good], Y[good], rr[good]

    sigmas = [8.0, 11.0, 15.0, 20.0, 26.0, 33.0]
    neff = []
    for s in sigmas:
        neff.append(float(np.exp(-(rr * rr) / (2.0 * s * s)).sum()))

    order = 2
    sigma = None
    for s, ne in zip(sigmas, neff):
        if ne >= 18.0:
            sigma = s
            break
    if sigma is None:
        order = 1
        for s, ne in zip(sigmas, neff):
            if ne >= 7.0:
                sigma = s
                break
    if sigma is None:
        return None

    wsp = np.exp(-(rr * rr) / (2.0 * sigma * sigma))
    Xn, Yn = X / 20.0, Y / 20.0
    if order == 2:
        Phi = np.column_stack([np.ones(len(ax)), Xn, Yn,
                               Xn * Xn, Yn * Yn, Xn * Yn])
    else:
        Phi = np.column_stack([np.ones(len(ax)), Xn, Yn])
    D = np.column_stack([dx, dy])

    # Start robust weights from the affine tracking field to protect shear layers.
    sc0 = max(0.06, 1.4826 * np.median(res0[good] if good.sum() >= 5 else res0))
    wr = 1.0 / (1.0 + (res0 / (2.5 * sc0)) ** 2)
    if good.sum() >= 5:
        wr_good = wr[good]
    else:
        wr_good = wr
    W = wsp * wr_good
    C = None
    for it in range(6):
        sw = W.sum() + 1e-12
        if order == 2:
            reg = np.array([1e-9, 1e-5 * sw, 1e-5 * sw,
                            0.005 * sw, 0.005 * sw, 0.005 * sw])
        else:
            reg = np.array([1e-9, 1e-5 * sw, 1e-5 * sw])
        H = Phi.T @ (Phi * W[:, None]) + np.diag(reg)
        C = np.linalg.solve(H, Phi.T @ (W[:, None] * D))
        R = D - Phi @ C
        rn = np.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2)
        sc = max(0.06, 1.4826 * np.median(rn))
        wr = 1.0 / (1.0 + (rn / (2.5 * sc)) ** 2)
        W = wsp * wr

    if order == 2:
        mx2 = 8.25 / 400.0
        u = C[0, 0] + (C[3, 0] + C[4, 0]) * mx2
        v = C[0, 1] + (C[3, 1] + C[4, 1]) * mx2
    else:
        u, v = C[0, 0], C[0, 1]
    return float(u), float(v)


def _sparse_dir(PA, PB, FA, FB):
    u0, v0 = _corr_init(FA, FB)
    coef, matched = _track(PA, PB, u0, v0)
    if coef is None:
        return None
    return _local_estimate(coef, matched)


def _ls48(A, B):
    n = A.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    x = (X - (n - 1) * 0.5) / 10.0
    y = (Y - (n - 1) * 0.5) / 10.0
    r2 = (x * x + y * y) * 100.0

    # initial central correlation
    w = np.exp(-((X - (n - 1) * 0.5) ** 2 +
                 (Y - (n - 1) * 0.5) ** 2) / (2.0 * 8.0 ** 2))
    a = (A - A.mean()) * w
    b = B - B.mean()
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    mid = n // 2
    R = 8
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    rr, cc = mid - R + j, mid - R + i
    u0 = cc - mid
    v0 = rr - mid
    if 1 <= cc < n - 1:
        u0 += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        v0 += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    for sg, its, s in ((1.5, 6, 6.0), (0.8, 6, 7.0), (0.0, 6, 7.0)):
        a = nd.gaussian_filter(A, sg) if sg else A
        b = nd.gaussian_filter(B, sg) if sg else B
        w0 = np.exp(-r2 / (2.0 * s * s))
        ay, ax = np.gradient(a)
        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy, xx = Y + V, X + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a
            ins = (yy >= 0) & (yy <= n - 1) & (xx >= 0) & (xx <= n - 1)
            sc = np.sqrt((w0 * r * r).sum() / (w0.sum() + 1e-12)) + 1e-9
            W = (w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()
            J = np.stack([gx, gx * x, gx * y, gy,
                          gy * x, gy * y], axis=-1).reshape(-1, 6)
            H = J.T @ (J * W[:, None])
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (W * r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break
    return float(p[0]), float(p[3])


def _dense_sym(A, B):
    k = (A.shape[0] - 48) // 2
    a = np.asarray(A[k:k + 48, k:k + 48], float)
    b = np.asarray(B[k:k + 48, k:k + 48], float)
    ab = _ls48(a, b)
    ba = _ls48(b, a)
    return 0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    FA = _prep(A, G)
    FB = _prep(B, G)
    PA = _points(FA)
    PB = _points(FB)

    if len(PA) + len(PB) > 430:
        return _dense_sym(A, B)

    na = np.hypot(PA[:, 0] - _C, PA[:, 1] - _C).__lt__(40.0).sum() if len(PA) else 0
    nb = np.hypot(PB[:, 0] - _C, PB[:, 1] - _C).__lt__(40.0).sum() if len(PB) else 0
    if max(na, nb) > 210 or min(len(PA), len(PB)) < 5:
        return _dense_sym(A, B)

    ab = _sparse_dir(PA, PB, FA, FB)
    ba = _sparse_dir(PB, PA, FB, FA)
    if ab is None or ba is None:
        return _dense_sym(A, B)
    return 0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1])
