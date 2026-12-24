import numpy as np
from scipy import ndimage as nd
from scipy import signal


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(A, B):
    q = 64
    k = (A.shape[0] - q) // 2
    a0 = A[k:k + q, k:k + q]
    b0 = B[k:k + q, k:k + q]
    yy, xx = np.mgrid[:q, :q]
    c = (q - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 9.0 ** 2))
    a = (a0 - (a0 * w).sum() / (w.sum() + 1e-12)) * w
    b = b0 - b0.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 11
    cc = q // 2
    S = corr[cc - R:cc + R + 1, cc - R:cc + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = int(np.clip(i, 1, 2 * R - 1))
    j = int(np.clip(j, 1, 2 * R - 1))
    du = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
    dv = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
    return float(du), float(dv)


def _noise_sigma(X):
    med = float(np.median(X))
    neg = med - X[X < med]
    if neg.size < 20:
        return float(np.std(X) + 1e-6)
    return float(max(np.median(neg) / 0.67448975, 1e-6))


def _box_sums(Z, w):
    n, m = Z.shape
    S = np.zeros((n + 1, m + 1), float)
    S[1:, 1:] = np.cumsum(np.cumsum(Z, axis=0), axis=1)
    return S[w:, w:] - S[:-w, w:] - S[w:, :-w] + S[:-w, :-w]


def _match_patch(A1, B1, Bsp, x0, y0, w, pred_dx, pred_dy, R, sigA):
    P = A1[y0:y0 + w, x0:x0 + w].astype(float)
    P0 = P - P.mean()
    pnorm2 = float((P0 * P0).sum())
    Np = float(w * w)
    if pnorm2 < 1e-9 or pnorm2 / Np < 0.45 * sigA * sigA:
        return None
    pnorm = np.sqrt(pnorm2)

    px = int(np.rint(pred_dx))
    py = int(np.rint(pred_dy))
    bx = x0 + px - R
    by = y0 + py - R
    h = w + 2 * R
    ny, nx = B1.shape
    if bx < 0 or by < 0 or bx + h > nx or by + h > ny:
        return None

    Bb = B1[by:by + h, bx:bx + h]
    num = signal.correlate2d(Bb, P0, mode='valid', method='direct')
    sq = _box_sums(Bb * Bb, w)
    s1 = _box_sums(Bb, w)
    varQ = np.maximum(sq - s1 * s1 / Np, 1e-12)
    corr = num / (pnorm * np.sqrt(varQ) + 1e-12)

    ii = int(np.argmax(corr))
    py_i, px_i = divmod(ii, corr.shape[1])
    qpk = float(corr[py_i, px_i])
    if not np.isfinite(qpk) or qpk < 0.09:
        return None

    sx = 0.0
    sy = 0.0
    if 0 < px_i < corr.shape[1] - 1:
        sx = _p3(corr[py_i, px_i - 1], corr[py_i, px_i],
                 corr[py_i, px_i + 1])
    if 0 < py_i < corr.shape[0] - 1:
        sy = _p3(corr[py_i - 1, px_i], corr[py_i, px_i],
                 corr[py_i + 1, px_i])
    dx_int = float(px + (px_i - R) + sx)
    dy_int = float(py + (py_i - R) + sy)
    dx, dy = dx_int, dy_int

    jy, ix = np.mgrid[:w, :w].astype(float)
    Yg = jy + y0
    Xg = ix + x0
    pn = np.sqrt(pnorm2 / Np) + 1e-12

    for _ in range(3):
        Q = nd.map_coordinates(
            Bsp, [Yg + dy, Xg + dx], order=3, mode='nearest', prefilter=False
        )
        qv = Q - Q.mean()
        qn = np.sqrt((qv * qv).sum() / Np) + 1e-12
        scale = pn / qn
        qs = qv * scale
        r = qs - P0
        qy, qx = np.gradient(qs)
        sc = np.sqrt(np.mean(r * r)) + 1e-9
        ww = 1.0 / (1.0 + (r / (2.5 * sc)) ** 2)
        Hxx = float((ww * qx * qx).sum())
        Hxy = float((ww * qx * qy).sum())
        Hyy = float((ww * qy * qy).sum())
        tr = Hxx + Hyy
        if tr < 1e-10:
            break
        reg = 1e-6 * tr + 1e-12
        H = np.array([[Hxx + reg, Hxy], [Hxy, Hyy + reg]], float)
        rhs = np.array([
            float((ww * qx * r).sum()),
            float((ww * qy * r).sum())
        ])
        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        dp = np.clip(dp, -0.75, 0.75)
        dx += float(dp[0])
        dy += float(dp[1])
        if abs(dp[0]) + abs(dp[1]) < 1e-3:
            break

    if abs(dx - dx_int) > 1.5 or abs(dy - dy_int) > 1.5:
        return None

    Q = nd.map_coordinates(
        Bsp, [Yg + dy, Xg + dx], order=3, mode='nearest', prefilter=False
    )
    qv = Q - Q.mean()
    qn = np.sqrt((qv * qv).sum()) + 1e-12
    qf = float((P0 * qv).sum() / (pnorm * qn))
    if qf < 0.09:
        return None

    info = max(pnorm2 / (Np * sigA * sigA + 1e-12) - 1.0, 0.05)
    return dx, dy, qf, info, w


def _fit_components(M, Y, base):
    keep = base > 1e-12
    if keep.sum() < M.shape[1]:
        return None
    M = M[keep]
    Y = Y[keep]
    b0 = base[keep]
    if np.linalg.matrix_rank(M) < M.shape[1]:
        return None
    coef = None
    wcur = b0.copy()
    for it in range(3):
        sw = np.sqrt(np.maximum(wcur, 1e-14))
        coef = np.linalg.lstsq(M * sw[:, None], Y * sw[:, None], rcond=None)[0]
        if it == 2:
            break
        res = Y - M @ coef
        rad = np.sqrt((res * res).sum(axis=1))
        sc = max(1.4826 * float(np.median(rad)), 0.03)
        wcur = b0 / (1.0 + (rad / (2.0 * sc)) ** 2)
    return coef


def _fit_field(obs, use_quad):
    if len(obs) == 0:
        return None, None
    S = 20.0
    ox = np.array([o[0] for o in obs], float)
    oy = np.array([o[1] for o in obs], float)
    Y2 = np.array([[o[2], o[3]] for o in obs], float)
    qv = np.array([o[4] for o in obs], float)
    info = np.array([o[5] for o in obs], float)
    ww = np.array([o[6] for o in obs], float)
    spatial = np.exp(-(ox * ox + oy * oy) / (2.0 * 18.0 * 18.0))
    base = spatial * np.maximum(qv, 0.04) ** 2 * np.clip(np.sqrt(info), 0.25, 2.2)

    X = ox / S
    Yc = oy / S
    if use_quad and len(obs) >= 6:
        Vp = ((ww * ww - 1.0) / 12.0) / (S * S)
        M = np.stack([
            np.ones(len(obs)), X, Yc,
            X * X + Vp, X * Yc, Yc * Yc + Vp
        ], axis=1)
        keep = base > 1e-12
        if keep.sum() >= 6 and np.linalg.matrix_rank(M[keep]) >= 6:
            coef = _fit_components(M, Y2, base)
            if coef is not None:
                return coef, 6

    if len(obs) >= 3:
        M = np.stack([np.ones(len(obs)), X, Yc], axis=1)
        keep = base > 1e-12
        if keep.sum() >= 3 and np.linalg.matrix_rank(M[keep]) >= 3:
            coef = _fit_components(M, Y2, base)
            if coef is not None:
                return coef, 3
    return None, None


def _predict(coef, order, ox, oy):
    if coef is None:
        return None
    S = 20.0
    X = ox / S
    Yc = oy / S
    if order == 6:
        row = np.array([1.0, X, Yc, X * X, X * Yc, Yc * Yc], float)
    else:
        row = np.array([1.0, X, Yc], float)
    p = row @ coef
    return float(p[0]), float(p[1])


def estimate(A, B, G):
    A0 = np.asarray(A, float) - np.asarray(G, float)
    B0 = np.asarray(B, float) - np.asarray(G, float)
    A0 -= np.median(A0)
    B0 -= np.median(B0)

    A1 = nd.gaussian_filter(A0, 0.55, mode='nearest')
    B1 = nd.gaussian_filter(B0, 0.55, mode='nearest')
    Bsp = nd.spline_filter(B1, order=3, mode='nearest')

    sigA = _noise_sigma(A1)
    gx0, gy0 = _init_shift(A1, B1)

    cx = 63.5
    cy = 63.5
    offs = (-24, -12, 0, 12, 24)
    obs = []

    # First pass: medium-large patches, wide search around the global peak.
    w1 = 26
    half = (w1 - 1) / 2.0
    for oy in offs:
        for ox in offs:
            x0 = int(np.rint(cx + ox - half))
            y0 = int(np.rint(cy + oy - half))
            r = _match_patch(A1, B1, Bsp, x0, y0, w1,
                             gx0, gy0, 10, sigA)
            if r is not None:
                dx, dy, qf, info, ww = r
                obs.append((float(ox), float(oy), dx, dy, qf, info, ww))

    coef1, ord1 = _fit_field(obs, True)

    # Second pass: smaller central patches, medium outer patches, local search.
    obs2 = []
    for oy in offs:
        for ox in offs:
            rad = np.hypot(ox, oy)
            if rad <= 8.0:
                ww = 18
            elif rad <= 18.0:
                ww = 22
            else:
                ww = 26
            pr = _predict(coef1, ord1, ox, oy)
            pdx, pdy = pr if pr is not None else (gx0, gy0)
            half = (ww - 1) / 2.0
            x0 = int(np.rint(cx + ox - half))
            y0 = int(np.rint(cy + oy - half))
            R = 6
            r = _match_patch(A1, B1, Bsp, x0, y0, ww,
                             pdx, pdy, R, sigA)
            if r is not None:
                dx, dy, qf, info, wused = r
                obs2.append((float(ox), float(oy), dx, dy, qf, info, wused))

    # Add a wide center fallback measurement.
    pr = _predict(coef1, ord1, 0.0, 0.0)
    pdx, pdy = pr if pr is not None else (gx0, gy0)
    ww = 30
    half = (ww - 1) / 2.0
    x0 = int(np.rint(cx - half))
    y0 = int(np.rint(cy - half))
    r = _match_patch(A1, B1, Bsp, x0, y0, ww, pdx, pdy, 6, sigA)
    if r is not None:
        dx, dy, qf, info, wused = r
        obs2.append((0.0, 0.0, dx, dy, qf, info, wused))

    coef2, ord2 = _fit_field(obs2, True)
    if coef2 is None:
        coef2, ord2 = _fit_field(obs, True)

    if coef2 is not None:
        if ord2 == 6:
            S = 20.0
            Vc = ((10.0 * 10.0 - 1.0) / 12.0) / (S * S)
            u = coef2[0, 0] + (coef2[3, 0] + coef2[5, 0]) * Vc
            v = coef2[0, 1] + (coef2[3, 1] + coef2[5, 1]) * Vc
        else:
            u = coef2[0, 0]
            v = coef2[0, 1]
        return float(u), float(v)

    allobs = obs2 + obs
    if allobs:
        wsum = 0.0
        usum = 0.0
        vsum = 0.0
        for o in allobs:
            wt = max(o[4], 0.04) ** 2 / (1.0 + (o[0] ** 2 + o[1] ** 2) / 300.0)
            usum += wt * o[2]
            vsum += wt * o[3]
            wsum += wt
        if wsum > 0.0:
            return float(usum / wsum), float(vsum / wsum)

    return float(gx0), float(gy0)
