import numpy as np
from scipy import ndimage as nd
from scipy import signal


def _peak3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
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
    R = 10
    cc = q // 2
    S = corr[cc - R:cc + R + 1, cc - R:cc + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = int(np.clip(i, 1, 2 * R - 1))
    j = int(np.clip(j, 1, 2 * R - 1))
    du = (j - R) + _peak3(S[i, j - 1], S[i, j], S[i, j + 1])
    dv = (i - R) + _peak3(S[i - 1, j], S[i, j], S[i + 1, j])
    return float(du), float(dv)


def _noise_sigma(X):
    med = np.median(X)
    neg = med - X[X < med]
    if neg.size < 20:
        return float(np.std(X) + 1e-6)
    return float(max(np.median(neg) / 0.67448975, 1e-6))


def _box_sums(Z, w):
    n, m = Z.shape
    S = np.zeros((n + 1, m + 1), float)
    S[1:, 1:] = np.cumsum(np.cumsum(Z, axis=0), axis=1)
    return S[w:, w:] - S[:-w, w:] - S[w:, :-w] + S[:-w, :-w]


def _match_patch(A1, B1, Bsp, x0, y0, w, pred_dx, pred_dy, R, sigA, sigB):
    P = A1[y0:y0 + w, x0:x0 + w].astype(float)
    Pm = P.mean()
    P0 = P - Pm
    pnorm2 = float((P0 * P0).sum())
    if pnorm2 < 1e-8 or pnorm2 / (w * w) < 1.20 * sigA * sigA:
        return None
    pnorm = np.sqrt(pnorm2)

    px = int(np.rint(pred_dx))
    py = int(np.rint(pred_dy))
    bx = x0 + px - R
    by = y0 + py - R
    h = w + 2 * R
    if bx < 0 or by < 0 or bx + h > B1.shape[1] or by + h > B1.shape[0]:
        return None

    Bb = B1[by:by + h, bx:bx + h]
    num = signal.correlate2d(Bb, P0, mode='valid')
    sq = _box_sums(Bb * Bb, w)
    s1 = _box_sums(Bb, w)
    varQ = np.maximum(sq - s1 * s1 / (w * w), 1e-12)
    corr = num / (pnorm * np.sqrt(varQ) + 1e-12)

    S = 2 * R + 1
    inner = corr[1:-1, 1:-1]
    idx = int(np.argmax(inner))
    ii = idx % (S - 2) + 1
    jj = idx // (S - 2) + 1
    qpk = float(corr[jj, ii])
    if qpk < 0.20 or varQ[jj, ii] < 1.05 * sigB * sigB:
        return None

    dx_int = float(px + (ii - R))
    dy_int = float(py + (jj - R))
    dx = dx_int
    dy = dy_int

    gy0, gx0 = np.gradient(P)
    jy, ix = np.mgrid[:w, :w].astype(float)
    Yg = jy + y0
    Xg = ix + x0
    Px, Py = gx0, gy0

    for _ in range(3):
        Q = nd.map_coordinates(
            Bsp, [Yg + dy, Xg + dx], order=3, mode='nearest', prefilter=False
        )
        q = Q - Q.mean()
        r = q - P0
        qy, qx = np.gradient(Q)
        gx = 0.5 * (Px + qx)
        gy = 0.5 * (Py + qy)
        sc = np.sqrt(np.mean(r * r)) + 1e-9
        ww = 1.0 / (1.0 + (r / (2.5 * sc)) ** 2)
        Hxx = float((ww * gx * gx).sum())
        Hxy = float((ww * gx * gy).sum())
        Hyy = float((ww * gy * gy).sum())
        tr = Hxx + Hyy
        if tr < 1e-10:
            break
        reg = 1e-6 * tr + 1e-12
        H = np.array([[Hxx + reg, Hxy], [Hxy, Hyy + reg]], float)
        rhs = np.array([
            float((ww * gx * r).sum()),
            float((ww * gy * r).sum())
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

    if abs(dx - dx_int) > 1.3 or abs(dy - dy_int) > 1.3:
        return None

    Q = nd.map_coordinates(
        Bsp, [Yg + dy, Xg + dx], order=3, mode='nearest', prefilter=False
    )
    q = Q - Q.mean()
    qn = np.sqrt((q * q).sum()) + 1e-12
    qf = float((P0 * q).sum() / (pnorm * qn))
    if qf < 0.24:
        return None

    info = max(pnorm2 / (w * w * sigA * sigA + 1e-12) - 1.0, 0.05)
    return dx, dy, qf, info


def _fit_components(M, Y, base):
    base = np.asarray(base, float)
    keep = base > 1e-10
    if keep.sum() < M.shape[1]:
        return None
    M = M[keep]
    Y = Y[keep]
    b0 = base[keep]
    coef = None
    wcur = b0.copy()
    for it in range(3):
        sw = np.sqrt(np.maximum(wcur, 1e-12))
        coef = np.linalg.lstsq(M * sw[:, None], Y * sw[:, None], rcond=None)[0]
        if it == 2:
            break
        res = Y - M @ coef
        rad = np.sqrt((res * res).sum(axis=1))
        sc = max(1.4826 * float(np.median(rad)), 0.035)
        hub = np.minimum(1.0, 1.5 * sc / (rad + 1e-9))
        wcur = b0 * hub
    return coef


def estimate(A, B, G):
    A0 = np.asarray(A, float) - np.asarray(G, float)
    B0 = np.asarray(B, float) - np.asarray(G, float)
    A0 -= np.median(A0)
    B0 -= np.median(B0)

    A1 = nd.gaussian_filter(A0, 0.55, mode='nearest')
    B1 = nd.gaussian_filter(B0, 0.55, mode='nearest')
    Bsp = nd.spline_filter(B1, order=3)

    sigA = _noise_sigma(A1)
    sigB = _noise_sigma(B1)

    gx0, gy0 = _init_shift(A1, B1)

    w = 16
    cx = 63.5
    cy = 63.5
    half = (w - 1) / 2.0
    obs = []

    off1 = (-8, 0, 8)
    for oy in off1:
        for ox in off1:
            x0 = int(np.rint(cx + ox - half))
            y0 = int(np.rint(cy + oy - half))
            r = _match_patch(A1, B1, Bsp, x0, y0, w,
                             gx0, gy0, 8, sigA, sigB)
            if r is not None:
                dx, dy, qf, info = r
                obs.append((float(ox), float(oy), dx, dy, qf, info))

    S = 20.0
    lincoef = None
    if len(obs) >= 3:
        M1 = np.array([[1.0, o[0] / S, o[1] / S] for o in obs], float)
        Y1 = np.array([[o[2], o[3]] for o in obs], float)
        b1 = np.array([
            (max(o[4], 0.05) ** 2) * np.clip(np.sqrt(o[5]), 0.3, 2.0)
            for o in obs
        ], float)
        if np.linalg.matrix_rank(M1) >= 3:
            lincoef = _fit_components(M1, Y1, b1)

    def predict(ox, oy):
        if lincoef is None:
            return gx0, gy0
        row = np.array([1.0, ox / S, oy / S], float)
        p = row @ lincoef
        return float(p[0]), float(p[1])

    off2 = (-24, -12, 0, 12, 24)
    for oy in off2:
        for ox in off2:
            if ox == 0 and oy == 0:
                continue
            pdx, pdy = predict(ox, oy)
            x0 = int(np.rint(cx + ox - half))
            y0 = int(np.rint(cy + oy - half))
            r = _match_patch(A1, B1, Bsp, x0, y0, w,
                             pdx, pdy, 7, sigA, sigB)
            if r is not None:
                dx, dy, qf, info = r
                obs.append((float(ox), float(oy), dx, dy, qf, info))

    if len(obs) < 3:
        return float(gx0), float(gy0)

    N = len(obs)
    ox = np.array([o[0] for o in obs], float)
    oy = np.array([o[1] for o in obs], float)
    Y2 = np.array([[o[2], o[3]] for o in obs], float)
    qv = np.array([o[4] for o in obs], float)
    info = np.array([o[5] for o in obs], float)
    spatial = np.exp(-(ox * ox + oy * oy) / (2.0 * 18.0 * 18.0))
    base = spatial * np.maximum(qv, 0.05) ** 2 * np.clip(np.sqrt(info), 0.3, 2.2)

    X = ox / S
    Yc = oy / S
    Vp = ((w * w - 1.0) / 12.0) / (S * S)
    Vc = ((10.0 * 10.0 - 1.0) / 12.0) / (S * S)

    Mq = np.stack([
        np.ones(N), X, Yc,
        X * X + Vp, X * Yc, Yc * Yc + Vp
    ], axis=1)
    keep = base > 1e-10
    if keep.sum() >= 8 and np.linalg.matrix_rank(Mq[keep]) >= 6:
        coef = _fit_components(Mq, Y2, base)
        if coef is not None:
            u = coef[0, 0] + (coef[3, 0] + coef[5, 0]) * Vc
            v = coef[0, 1] + (coef[3, 1] + coef[5, 1]) * Vc
            return float(u), float(v)

    Ml = np.stack([np.ones(N), X, Yc], axis=1)
    if keep.sum() >= 4 and np.linalg.matrix_rank(Ml[keep]) >= 3:
        coef = _fit_components(Ml, Y2, base)
        if coef is not None:
            return float(coef[0, 0]), float(coef[0, 1])

    return float(gx0), float(gy0)
