import numpy as np
from scipy import ndimage as nd
from scipy.optimize import linear_sum_assignment

_C = 63.5
_MX2 = 8.25 / 400.0


def _p3(l, c, r):
    d = l - 2.0 * c + r
    if not np.isfinite(d) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _prep(X, G):
    R = np.asarray(X, float) - np.asarray(G, float)
    return nd.gaussian_filter(R, 0.75) - nd.gaussian_filter(R, 3.0)


def _points(F):
    n = F.shape[0]
    med = float(np.median(F))
    sig = 1.4826 * float(np.median(np.abs(F - med))) + 1e-9
    mx = nd.maximum_filter(F, size=3, mode='nearest')
    ys, xs = np.where((F == mx) & (F > med + 2.60 * sig))
    if len(ys) == 0:
        return np.zeros((0, 3), float)
    g = np.arange(-2, 3, dtype=float)
    gy, gx = np.meshgrid(g, g, indexing='ij')
    out = []
    for y, x in zip(ys, xs):
        if y < 3 or x < 3 or y >= n - 3 or x >= n - 3:
            continue
        peak = float(F[y, x])
        P = F[y - 2:y + 3, x - 2:x + 3]
        W = np.maximum(P - 0.08 * peak, 0.0)
        sw = float(W.sum())
        if sw > 0.0:
            px = x + float((W * gx).sum() / sw)
            py = y + float((W * gy).sum() / sw)
        else:
            px, py = float(x), float(y)
        out.append((float(px), float(py), float(peak / sig)))
    if not out:
        return np.zeros((0, 3), float)
    return np.asarray(out, float)


def _corr_init(FA, FB, sigma=22.0):
    n = FA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - _C) ** 2 + (Y - _C) ** 2) /
               (2.0 * sigma * sigma))
    a = (FA - float(FA.mean())) * w
    b = (FB - float(FB.mean())) * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    mid = n // 2
    R = 9
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(min(max(j, 1), 2 * R - 1))
    i = int(min(max(i, 1), 2 * R - 1))
    rr, cc = mid - R + j, mid - R + i
    du = float(cc - mid)
    dv = float(rr - mid)
    if 1 <= cc < n - 1:
        du += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        dv += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(np.clip(du, -9.5, 9.5)), float(np.clip(dv, -9.5, 9.5))


def _fit_affine(ax, ay, dx, dy):
    m = len(ax)
    if m == 0:
        return None
    X = (ax - _C) / 20.0
    Y = (ay - _C) / 20.0
    Phi = np.column_stack([np.ones(m), X, Y])
    D = np.column_stack([dx, dy])
    r2 = (ax - _C) ** 2 + (ay - _C) ** 2
    wsp = np.exp(-r2 / (2.0 * 26.0 ** 2))
    wsp = np.maximum(wsp, 1e-6)
    if m < 4:
        sw = float(wsp.sum()) + 1e-12
        C = np.zeros((3, 2), float)
        C[0] = (wsp[:, None] * D).sum(axis=0) / sw
        return C
    W = wsp.copy()
    C = None
    for it in range(4):
        sw = float(W.sum()) + 1e-12
        H = Phi.T @ (Phi * W[:, None]) + np.diag([1e-9, 1e-5 * sw, 1e-5 * sw])
        b = Phi.T @ (W[:, None] * D)
        try:
            C = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            C = np.linalg.lstsq(H, b, rcond=None)[0]
        if it == 3:
            break
        Rr = D - Phi @ C
        rn = np.hypot(Rr[:, 0], Rr[:, 1])
        sc = max(0.06, 1.4826 * float(np.median(rn)))
        wr = 1.0 / (1.0 + (rn / (2.5 * sc)) ** 2)
        W = wsp * wr
    return C


def _match(Ap, B, pred, maxd):
    if len(Ap) == 0 or len(B) == 0:
        return None
    Cst = ((pred[:, 0:1] - B[None, :, 0]) ** 2 +
           (pred[:, 1:2] - B[None, :, 1]) ** 2)
    rows, cols = linear_sum_assignment(Cst)
    ok = Cst[rows, cols] < maxd * maxd
    if int(ok.sum()) < 4:
        return None
    rows, cols = rows[ok], cols[ok]
    return Ap[rows], B[cols]


def _track(PA, PB, u0, v0, dens):
    if len(PA) == 0 or len(PB) == 0:
        return None, None
    ra = np.hypot(PA[:, 0] - _C, PA[:, 1] - _C)
    rb = np.hypot(PB[:, 0] - _C, PB[:, 1] - _C)
    A = PA[ra < 38.0]
    B = PB[rb < 45.5]
    if len(A) < 4 or len(B) < 4:
        return None, None

    coef = np.zeros((3, 2), float)
    coef[0, 0] = u0
    coef[0, 1] = v0
    matched = None

    rA = np.hypot(A[:, 0] - _C, A[:, 1] - _C)
    inner = int((rA < 18.0).sum())
    anchored = (inner >= 6 and dens > 1.1)
    if anchored:
        stages = ((18.0, 6.8), (27.0, 4.5), (38.0, 3.0))
    else:
        stages = ((38.0, 6.5), (38.0, 4.2), (38.0, 2.9))

    for rad, maxd in stages:
        Ap = A[rA <= rad]
        if len(Ap) < 4:
            continue
        X = (Ap[:, 0] - _C) / 20.0
        Y = (Ap[:, 1] - _C) / 20.0
        Phi = np.column_stack([np.ones(len(Ap)), X, Y])
        pred = Ap[:, :2] + Phi @ coef
        mt = _match(Ap, B, pred, maxd)
        if mt is None:
            continue
        pa, pb = mt
        dx = pb[:, 0] - pa[:, 0]
        dy = pb[:, 1] - pa[:, 1]
        Cn = _fit_affine(pa[:, 0], pa[:, 1], dx, dy)
        if Cn is None:
            continue
        coef = Cn
        matched = (pa[:, 0], pa[:, 1], dx, dy)
    if matched is None and anchored:
        # Fall back to the original flat progressive search if anchoring failed.
        for maxd in (6.5, 4.2, 2.9):
            X = (A[:, 0] - _C) / 20.0
            Y = (A[:, 1] - _C) / 20.0
            Phi = np.column_stack([np.ones(len(A)), X, Y])
            pred = A[:, :2] + Phi @ coef
            mt = _match(A, B, pred, maxd)
            if mt is None:
                continue
            pa, pb = mt
            dx = pb[:, 0] - pa[:, 0]
            dy = pb[:, 1] - pa[:, 1]
            Cn = _fit_affine(pa[:, 0], pa[:, 1], dx, dy)
            if Cn is None:
                continue
            coef = Cn
            matched = (pa[:, 0], pa[:, 1], dx, dy)
    return coef, matched


def _local_estimate(coef, matched, dens):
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
    if int(good.sum()) >= 5:
        ax, ay, dx, dy = ax[good], ay[good], dx[good], dy[good]
        X, Y, rr = X[good], Y[good], rr[good]

    if dens > 3.0:
        sigmas = (6.5, 8.0, 11.0, 15.0, 20.0, 26.0, 33.0)
        needq = 14.0
    elif dens > 1.5:
        sigmas = (6.5, 8.0, 11.0, 15.0, 20.0, 26.0, 33.0)
        needq = 16.0
    else:
        sigmas = (8.0, 11.0, 15.0, 20.0, 26.0, 33.0)
        needq = 18.0

    order = 2
    sigma = None
    for s in sigmas:
        w0 = np.exp(-(rr * rr) / (2.0 * s * s))
        ne = float(w0.sum())
        if ne < needq:
            continue
        if dens > 2.5:
            sw = ne + 1e-12
            mx = float((w0 * X).sum() / sw)
            my = float((w0 * Y).sum() / sw)
            vx = float((w0 * (X - mx) ** 2).sum() / sw)
            vy = float((w0 * (Y - my) ** 2).sum() / sw)
            if (vx < (0.08 * s) ** 2 or vy < (0.08 * s) ** 2 or
                    np.hypot(mx, my) > 1.02 * s):
                continue
        sigma = s
        break
    if sigma is None:
        order = 1
        for s in sigmas:
            ne = float(np.exp(-(rr * rr) / (2.0 * s * s)).sum())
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

    rbase = res0[good] if int(good.sum()) >= 5 else res0
    sc0 = max(0.06, 1.4826 * float(np.median(rbase)))
    wr = 1.0 / (1.0 + (res0 / (2.5 * sc0)) ** 2)
    wr_good = wr[good] if int(good.sum()) >= 5 else wr
    W = wsp * wr_good
    C = None
    for it in range(6):
        sw = float(W.sum()) + 1e-12
        if order == 2:
            reg = np.array([1e-9, 1e-5 * sw, 1e-5 * sw,
                            0.005 * sw, 0.005 * sw, 0.005 * sw])
        else:
            reg = np.array([1e-9, 1e-5 * sw, 1e-5 * sw])
        H = Phi.T @ (Phi * W[:, None]) + np.diag(reg)
        b = Phi.T @ (W[:, None] * D)
        try:
            C = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            C = np.linalg.lstsq(H, b, rcond=None)[0]
        Rr = D - Phi @ C
        rn = np.hypot(Rr[:, 0], Rr[:, 1])
        sc = max(0.06, 1.4826 * float(np.median(rn)))
        wr = 1.0 / (1.0 + (rn / (2.5 * sc)) ** 2)
        W = wsp * wr

    if order == 2:
        u = C[0, 0] + (C[3, 0] + C[4, 0]) * _MX2
        v = C[0, 1] + (C[3, 1] + C[4, 1]) * _MX2
    else:
        u, v = C[0, 0], C[0, 1]
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return float(u), float(v)


def _sparse_dir(PA, PB, FA, FB, sigma, dens):
    u0, v0 = _corr_init(FA, FB, sigma)
    coef, matched = _track(PA, PB, u0, v0, dens)
    if coef is None:
        return None
    return _local_estimate(coef, matched, dens)


def _ls48(A, B):
    n = A.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    x = (X - (n - 1) * 0.5) / 10.0
    y = (Y - (n - 1) * 0.5) / 10.0
    r2 = (x * x + y * y) * 100.0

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
    u0 = float(cc - mid)
    v0 = float(rr - mid)
    if 1 <= cc < n - 1:
        u0 += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        v0 += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    for sg, its, s in ((1.5, 6, 6.0), (0.8, 6, 7.0), (0.0, 6, 7.0)):
        aa = nd.gaussian_filter(A, sg) if sg else A
        bb = nd.gaussian_filter(B, sg) if sg else B
        w0 = np.exp(-r2 / (2.0 * s * s))
        ay, ax = np.gradient(aa)
        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy, xx = Y + V, X + U
            bw = nd.map_coordinates(bb, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - aa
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

    ra = np.hypot(PA[:, 0] - _C, PA[:, 1] - _C) if len(PA) else np.zeros(0)
    rb = np.hypot(PB[:, 0] - _C, PB[:, 1] - _C) if len(PB) else np.zeros(0)
    na = int((ra < 38.0).sum())
    nb = int((rb < 38.0).sum())
    dens = 0.5 * (na + nb) * 100.0 / (np.pi * 38.0 * 38.0)

    dense = (len(PA) + len(PB) > 430 or max(na, nb) > 210 or
             min(len(PA), len(PB)) < 5)
    if dense:
        return _dense_sym(A, B)

    sigma = float(np.clip(24.0 / np.sqrt(max(dens, 0.8)), 14.0, 27.0))
    ab = _sparse_dir(PA, PB, FA, FB, sigma, dens)
    ba = _sparse_dir(PB, PA, FB, FA, sigma, dens)
    if ab is None or ba is None:
        return _dense_sym(A, B)
    u = 0.5 * (ab[0] - ba[0])
    v = 0.5 * (ab[1] - ba[1])
    if not np.isfinite(u) or not np.isfinite(v):
        return _dense_sym(A, B)
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))
