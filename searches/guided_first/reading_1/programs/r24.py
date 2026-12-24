import numpy as np
from scipy import ndimage as nd
from scipy import signal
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
    w = np.exp(-((X - _C) ** 2 + (Y - _C) ** 2) / (2.0 * sigma * sigma))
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
    wsp = np.maximum(np.exp(-r2 / (2.0 * 26.0 ** 2)), 1e-6)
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
    anchored = (inner >= 7 and dens > 1.7)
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


def _ls48(A, B, scale=1.0):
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
    for sg, its, s0 in ((1.5, 6, 6.0), (0.8, 6, 7.0), (0.0, 6, 7.0)):
        s = s0 * scale
        aa = nd.gaussian_filter(A, sg) if sg else A
        bb = nd.gaussian_filter(B, sg) if sg else B
        w0 = np.exp(-r2 / (2.0 * s * s))
        ay, ax = np.gradient(aa)
        bbp = nd.spline_filter(np.asarray(bb, float), order=3, mode='nearest')
        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy, xx = Y + V, X + U
            bw = nd.map_coordinates(bbp, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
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
            try:
                dp = -np.linalg.solve(H, J.T @ (W * r.ravel()))
            except np.linalg.LinAlgError:
                break
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break
    return p


def _raw_pair(A, B, G, scale=1.0):
    k = 40
    ca = np.asarray(A[k:88, k:88], float) - np.asarray(G[k:88, k:88], float)
    cb = np.asarray(B[k:88, k:88], float) - np.asarray(G[k:88, k:88], float)
    if ca.shape != (48, 48) or cb.shape != (48, 48):
        return None, None
    pa = _ls48(ca, cb, scale)
    pb = _ls48(cb, ca, scale)
    if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
        return None, None
    return pa, pb


def _img_pair(FA, FB, scale=1.0):
    k = 40
    ca = np.asarray(FA[k:88, k:88], float)
    cb = np.asarray(FB[k:88, k:88], float)
    if ca.shape != (48, 48) or cb.shape != (48, 48):
        return None, None
    pa = _ls48(ca, cb, scale)
    pb = _ls48(cb, ca, scale)
    if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
        return None, None
    return pa, pb


def _raw_center(pa, pb):
    return 0.5 * (pa[0] - pb[0]), 0.5 * (pa[3] - pb[3])


def _ncc_pred(FA, FB, cy, cx, w, pred, R=9, rwin=4):
    h = w // 2
    n = FA.shape[0]
    s = w + 2 * R
    if (cy - h < 0 or cx - h < 0 or cy - h + w > n or cx - h + w > n or
            cy - h - R < 0 or cx - h - R < 0 or
            cy - h - R + s > n or cx - h - R + s > n):
        return None
    P = FA[cy - h:cy + h + 1, cx - h:cx + h + 1]
    T = P - float(P.mean())
    tn2 = float((T * T).sum())
    if tn2 <= 1e-10:
        return None
    y0, x0 = cy - h - R, cx - h - R
    B = FB[y0:y0 + s, x0:x0 + s]
    corr = signal.fftconvolve(B, T[::-1, ::-1], mode='valid')
    m = 2 * R + 1
    if corr.shape != (m, m):
        return None

    I = np.zeros((s + 1, s + 1), float)
    Q = np.zeros((s + 1, s + 1), float)
    I[1:, 1:] = B.cumsum(0).cumsum(1)
    Q[1:, 1:] = (B * B).cumsum(0).cumsum(1)
    sm = (I[w:s + 1, w:s + 1] - I[0:m, w:s + 1]
          - I[w:s + 1, 0:m] + I[0:m, 0:m])
    sq = (Q[w:s + 1, w:s + 1] - Q[0:m, w:s + 1]
          - Q[w:s + 1, 0:m] + Q[0:m, 0:m])
    varB = sq - sm * sm / float(w * w)
    N = corr / (np.sqrt(tn2 * np.maximum(varB, 1e-12)) + 1e-12)

    pj0 = R + int(round(pred[1]))
    pi0 = R + int(round(pred[0]))
    jj, ii = np.mgrid[:m, :m]
    am = ((np.abs(jj - pj0) <= rwin) & (np.abs(ii - pi0) <= rwin))
    if not np.any(am):
        return None
    M = np.where(am, N, -1e9)
    j, i = np.unravel_index(np.argmax(M), M.shape)
    j, i = int(j), int(i)
    if j <= 0 or i <= 0 or j >= m - 1 or i >= m - 1:
        return None
    c0 = float(N[j, i])
    if c0 < 0.11:
        return None

    ring = N[((jj - j) ** 2 + (ii - i) ** 2) >= 12.0]
    if ring.size < 8:
        return None
    med = float(np.median(ring))
    mad = 1.4826 * float(np.median(np.abs(ring - med))) + 1e-6
    snr = (c0 - med) / mad
    if snr < 1.2:
        return None

    N2 = N.copy()
    j0, j1 = max(0, j - 3), min(m, j + 4)
    i0, i1 = max(0, i - 3), min(m, i + 4)
    N2[j0:j1, i0:i1] = -1e9
    second = float(np.max(N2))
    uniq = max(0.15, 1.0 - max(second, 0.0) / max(c0, 1e-6))
    if uniq < 0.16:
        return None

    sx = _p3(N[j, i - 1], N[j, i], N[j, i + 1])
    sy = _p3(N[j - 1, i], N[j, i], N[j + 1, i])
    u = float(i - R) + sx
    v = float(j - R) + sy
    if abs(u - pred[0]) > rwin + 1.6 or abs(v - pred[1]) > rwin + 1.6:
        return None
    if abs(u) > 9.6 or abs(v) > 9.6:
        return None
    q = max(c0, 0.03) * min(1.0, snr / 3.2) * uniq
    if q < 0.010:
        return None
    return u, v, float(q)


def _fit_grid_obs(obs):
    if len(obs) < 4:
        return None
    O = np.asarray(obs, float)
    x, y, dx, dy = O[:, 0], O[:, 1], O[:, 2], O[:, 3]
    q = np.maximum(O[:, 4], 1e-4)
    r2 = x * x + y * y
    D = np.column_stack([dx, dy])

    chosen_w = None
    order = 0
    for s in (8.0, 10.0, 12.0, 15.0, 18.0, 22.0, 26.0):
        w0 = q * np.exp(-r2 / (2.0 * s * s))
        sw = float(w0.sum())
        if sw <= 1e-14:
            continue
        w2 = float((w0 * w0).sum()) + 1e-18
        neff = sw * sw / w2
        mx = float((w0 * x).sum() / sw)
        my = float((w0 * y).sum() / sw)
        vx = float((w0 * (x - mx) ** 2).sum() / sw)
        vy = float((w0 * (y - my) ** 2).sum() / sw)
        offn = np.hypot(mx, my) / max(s, 1.0)
        if (order == 0 and neff >= 9.0 and
                vx > (0.075 * s) ** 2 and vy > (0.075 * s) ** 2 and
                offn < 0.95):
            chosen_w, order = w0, 2
            break
        if (order == 0 and neff >= 4.2 and
                vx > (0.040 * s) ** 2 and vy > (0.040 * s) ** 2 and
                offn < 1.25):
            chosen_w, order = w0, 1

    if chosen_w is None:
        if len(O) >= 3:
            s = 26.0
            chosen_w = q * np.exp(-r2 / (2.0 * s * s))
            order = 1
        else:
            sw = float(q.sum()) + 1e-12
            return (float((q * dx).sum() / sw), float((q * dy).sum() / sw))

    Xn, Yn = x / 20.0, y / 20.0
    if order == 2:
        Phi = np.column_stack([np.ones(len(x)), Xn, Yn,
                               Xn * Xn, Yn * Yn, Xn * Yn])
        regv = np.array([1e-9, 2e-5, 2e-5,
                         0.007, 0.007, 0.008], float)
    else:
        Phi = np.column_stack([np.ones(len(x)), Xn, Yn])
        regv = np.array([1e-9, 3e-5, 3e-5], float)

    w0 = chosen_w.copy()
    ww = w0.copy()
    C = None
    for it in range(5):
        sw = float(ww.sum()) + 1e-12
        H = Phi.T @ (Phi * ww[:, None]) + np.diag(regv * sw + 1e-12)
        b = Phi.T @ (ww[:, None] * D)
        try:
            C = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            C = np.linalg.lstsq(H, b, rcond=None)[0]
        if it == 4:
            break
        Rr = D - Phi @ C
        rn = np.hypot(Rr[:, 0], Rr[:, 1])
        sc = max(0.06, 1.4826 * float(np.median(rn)))
        ww = w0 / (1.0 + (rn / (2.5 * sc)) ** 2)

    if C is None:
        return None
    u, v = float(C[0, 0]), float(C[0, 1])
    if order == 2:
        u += _MX2 * float(C[3, 0] + C[4, 0])
        v += _MX2 * float(C[3, 1] + C[4, 1])
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return u, v


def _grid_dir(FA, FB, p, w, offsets):
    obs = []
    for oy in offsets:
        for ox in offsets:
            cy, cx = 64 + int(oy), 64 + int(ox)
            xn = (ox + 0.5) / 10.0
            yn = (oy + 0.5) / 10.0
            pu = float(p[0] + p[1] * xn + p[2] * yn)
            pv = float(p[3] + p[4] * xn + p[5] * yn)
            if abs(pu) > 9.2 or abs(pv) > 9.2:
                continue
            r = _ncc_pred(FA, FB, cy, cx, w, (pu, pv), R=9, rwin=4)
            if r is None:
                continue
            u, v, q = r
            obs.append((float(cx) - _C, float(cy) - _C, u, v, q))

    if len(obs) < 8:
        return None
    O = np.asarray(obs, float)
    qs = O[:, 4]
    if float(qs.sum()) < 0.30:
        return None
    cen = (np.abs(O[:, 0]) <= 8.5) & (np.abs(O[:, 1]) <= 8.5)
    if int(cen.sum()) < 2:
        return None
    est = _fit_grid_obs(obs)
    if est is None:
        return None
    return float(est[0]), float(est[1]), float(qs.sum())


def _dense_grid_sym(FA, FB, pfa, pfb):
    w = 19
    offs = (-16, -8, 0, 8, 16)
    ab = _grid_dir(FA, FB, pfa, w, offs)
    if ab is None:
        w = 23
        offs = (-20, -10, 0, 10, 20)
        ab = _grid_dir(FA, FB, pfa, w, offs)
    if ab is None:
        return None
    ba = _grid_dir(FB, FA, pfb, w, offs)
    if ba is None:
        return None
    if abs(ab[0] + ba[0]) > 0.90 or abs(ab[1] + ba[1]) > 0.90:
        return None
    return 0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1])


def _dense(A, B, G, FA, FB, weak=False):
    pa, pb = _raw_pair(A, B, G, 1.0)
    dog_init = False
    if pa is None:
        pa, pb = _img_pair(FA, FB, 1.0)
        dog_init = True
        if pa is None:
            return 0.0, 0.0
    ur, vr = _raw_center(pa, pb)

    if weak and not dog_init:
        da, db = _img_pair(FA, FB, 1.0)
        if da is not None:
            ud, vd = _raw_center(da, db)
            if np.hypot(ud - ur, vd - vr) < 0.85:
                ur = 0.60 * ud + 0.40 * ur
                vr = 0.60 * vd + 0.40 * vr

    grads = []
    for p in (pa, pb):
        grads.extend([p[1], p[2], p[4], p[5]])
    gmax = float(np.max(np.abs(grads))) if grads else 0.0

    if gmax < 0.11:
        qa, qb = _raw_pair(A, B, G, 0.65)
        if qa is not None:
            un, vn = _raw_center(qa, qb)
            variation = float(np.hypot(ur - un, vr - vn))
        else:
            variation = 0.0
        if variation < 0.16:
            return ur, vr

    g = _dense_grid_sym(FA, FB, pa, pb)
    if g is None:
        return ur, vr
    gu, gv = g
    if np.hypot(gu - ur, gv - vr) > 1.10:
        return ur, vr
    return 0.5 * (gu + ur), 0.5 * (gv + vr)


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

    scores = []
    if len(PA):
        scores.append(PA[:, 2])
    if len(PB):
        scores.append(PB[:, 2])
    if scores:
        smed = float(np.median(np.concatenate(scores)))
    else:
        smed = 0.0
    weak = (min(len(PA), len(PB)) < 8 or
            (smed > 0.0 and smed < 3.25) or
            (len(PA) + len(PB) > 430 and smed < 3.60))

    dense = (len(PA) + len(PB) > 430 or max(na, nb) > 210 or
             min(len(PA), len(PB)) < 5)

    if dense:
        u, v = _dense(A, B, G, FA, FB, weak)
    else:
        sigma = 22.0
        ab = _sparse_dir(PA, PB, FA, FB, sigma, dens)
        ba = _sparse_dir(PB, PA, FB, FA, sigma, dens)
        if ab is not None and ba is not None:
            u = 0.5 * (ab[0] - ba[0])
            v = 0.5 * (ab[1] - ba[1])
        else:
            u, v = _dense(A, B, G, FA, FB, weak)

    if not np.isfinite(u) or not np.isfinite(v):
        u, v = _dense(A, B, G, FA, FB, weak)
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))
