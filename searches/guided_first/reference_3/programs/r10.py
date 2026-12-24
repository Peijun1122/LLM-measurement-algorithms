import numpy as np
from scipy import ndimage as nd

_C0 = 63.5
_Q = 80
_OFF = (128 - _Q) // 2
_YY, _XX = np.mgrid[:_Q, :_Q].astype(float)
_CXL = (_Q - 1) / 2.0
_PX = (_XX - _CXL) / 10.0
_PY = (_YY - _CXL) / 10.0
_PR2 = (_XX - _CXL) ** 2 + (_YY - _CXL) ** 2
_PBASIS = np.stack(
    [np.ones_like(_PX), _PX, _PY, _PX * _PX, _PX * _PY, _PY * _PY], axis=-1
).reshape(-1, 6)
_MEAN_X2_10 = 8.25 / 100.0
_Y128, _X128 = np.mgrid[:128, :128].astype(float)
_MARGIN = 9


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial_shift(A, B):
    q = 64
    k = (A.shape[0] - q) // 2
    a0 = A[k:k + q, k:k + q]
    b0 = B[k:k + q, k:k + q]
    yy, xx = np.mgrid[:q, :q].astype(float)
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
    du = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
    dv = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
    return float(du), float(dv)


def _intensity_base(A, B):
    p = np.zeros(12, float)
    u0, v0 = _initial_shift(A, B)
    p[0] = u0
    p[6] = v0

    Ac = A[_OFF:_OFF + _Q, _OFF:_OFF + _Q]
    Bc = B[_OFF:_OFF + _Q, _OFF:_OFF + _Q]

    stages = (
        (1.40, 4, 6.5, False),
        (0.80, 4, 7.5, True),
        (0.00, 4, 7.5, True),
    )

    for sigma, iters, sw, quadratic in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(Ac, sigma, mode='nearest')
            b = nd.gaussian_filter(Bc, sigma, mode='nearest')
        else:
            a = Ac
            b = Bc

        ay, ax = np.gradient(a)
        w0 = np.exp(-_PR2 / (2.0 * sw * sw))

        if quadratic:
            active = list(range(12))
        else:
            active = [0, 1, 2, 6, 7, 8]
        k0 = active.index(0)
        k6 = active.index(6)

        for _ in range(iters):
            U = (p[0] + p[1] * _PX + p[2] * _PY +
                 p[3] * _PX * _PX + p[4] * _PX * _PY + p[5] * _PY * _PY)
            V = (p[6] + p[7] * _PX + p[8] * _PY +
                 p[9] * _PX * _PX + p[10] * _PX * _PY + p[11] * _PY * _PY)

            yy = _YY + V
            xx = _XX + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            inside = ((yy >= 0.0) & (yy <= _Q - 1.0) &
                      (xx >= 0.0) & (xx <= _Q - 1.0))
            wi = w0 * inside
            den = float(wi.sum()) + 1e-12
            sc = float(np.sqrt((wi * r * r).sum() / den)) + 1e-9
            w = wi / (1.0 + (r / (2.0 * sc)) ** 2)

            gx = gx.ravel()
            gy = gy.ravel()
            rf = r.ravel()
            wf = w.ravel()

            cols = []
            for idx in active:
                if idx < 6:
                    cols.append(gx * _PBASIS[:, idx])
                else:
                    cols.append(gy * _PBASIS[:, idx - 6])
            J = np.stack(cols, axis=1)
            H = J.T @ (J * wf[:, None])
            rhs = J.T @ (wf * rf)
            tr = float(np.trace(H)) + 1e-12
            H += np.eye(H.shape[0]) * (2e-4 * tr + 1e-12)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]

            for kk, idx in enumerate(active):
                val = float(dp[kk])
                if idx in (0, 6):
                    val = float(np.clip(val, -1.0, 1.0))
                else:
                    val = float(np.clip(val, -0.5, 0.5))
                p[idx] += val

            if abs(dp[k0]) + abs(dp[k6]) < 1.5e-3:
                break

    u = p[0] + (p[3] + p[5]) * _MEAN_X2_10
    v = p[6] + (p[9] + p[11]) * _MEAN_X2_10
    return p, float(u), float(v)


def _base_field(p, x, y):
    xd = (x - _C0) / 10.0
    yd = (y - _C0) / 10.0
    u = (p[0] + p[1] * xd + p[2] * yd +
         p[3] * xd * xd + p[4] * xd * yd + p[5] * yd * yd)
    v = (p[6] + p[7] * xd + p[8] * yd +
         p[9] * xd * xd + p[10] * xd * yd + p[11] * yd * yd)
    return u, v


def _detect_centers(A):
    S = nd.gaussian_filter(A, 0.80, mode='nearest')
    D = S - nd.gaussian_filter(A, 2.60, mode='nearest')
    med = float(np.median(D))
    below = D[D < med]
    if below.size > 40:
        sig = float(np.median(med - below) / 0.67448975)
    else:
        sig = float(np.std(D))
    sig = max(sig, 1e-7)

    mx = nd.maximum_filter(D, size=3, mode='nearest')
    mask = (D > med + 2.6 * sig) & (D >= mx)
    mask[:_MARGIN, :] = False
    mask[-_MARGIN:, :] = False
    mask[:, :_MARGIN] = False
    mask[:, -_MARGIN:] = False

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, float)

    r2 = (xs - _C0) ** 2 + (ys - _C0) ** 2
    keep = r2 < 42.0 ** 2
    ys = ys[keep]
    xs = xs[keep]
    r2 = r2[keep]
    if ys.size == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, float)

    snr = np.maximum((D[ys, xs] - med) / sig, 1.0)
    score = snr / (1.0 + r2 / 1600.0)
    order = np.argsort(-score)
    if order.size > 220:
        order = order[:220]
    return ys[order], xs[order], snr[order]


def _wls(M, Y, w, ridge=2e-4):
    sw = np.sqrt(np.maximum(w, 1e-14))
    Mw = M * sw[:, None]
    Yw = Y * sw[:, None]
    H = Mw.T @ Mw
    tr = float(np.trace(H)) + 1e-12
    H += np.eye(H.shape[0]) * (ridge * tr + 1e-12)
    rhs = Mw.T @ Yw
    try:
        coef = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(Mw, Yw, rcond=None)[0]
    return coef


def _local_residual_fit(px, py, qx, qy, wq):
    rx = px - _C0
    ry = py - _C0
    r2 = rx * rx + ry * ry

    hs = (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0,
          16.0, 19.0, 22.0, 26.0, 30.0, 34.0)
    h = hs[-1]
    w0 = None
    sw = 0.0
    for hh in hs:
        ww = wq * np.exp(-r2 / (2.0 * hh * hh))
        s = float(ww.sum())
        h = hh
        w0 = ww
        sw = s
        if s >= 10.0:
            break

    if w0 is None or sw < 1.0:
        return None

    x = rx / h
    y = ry / h
    nloc = int(np.sum(w0 > 0.05))
    if nloc >= 8 and sw >= 13.0:
        order = 2
        M = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    elif nloc >= 4 and sw >= 4.0:
        order = 1
        M = np.stack([np.ones_like(x), x, y], axis=1)
    else:
        order = 0
        M = np.ones((len(x), 1), float)

    Y = np.column_stack([qx, qy])
    w = w0.copy()
    coef = None
    rad = None
    for _ in range(4):
        coef = _wls(M, Y, w, ridge=3e-4)
        R = Y - M @ coef
        rad = np.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2)
        sel = w0 > 1e-7
        if int(sel.sum()) >= 2:
            sc = 1.4826 * float(np.median(rad[sel]))
        else:
            sc = float(np.median(rad))
        sc = max(sc, 0.08)
        w = w0 / (1.0 + (rad / (4.0 * sc)) ** 2)

    if coef is None or not np.isfinite(coef).all():
        return None

    R = Y - M @ coef
    rad = np.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2)
    swf = float(w.sum()) + 1e-12
    scatter = float(np.sqrt((w * rad * rad).sum() / swf))

    if order == 2:
        factor = 8.25 / (h * h)
        cu = float(coef[0, 0] + (coef[3, 0] + coef[5, 0]) * factor)
        cv = float(coef[0, 1] + (coef[3, 1] + coef[5, 1]) * factor)
    else:
        cu = float(coef[0, 0])
        cv = float(coef[0, 1])

    return cu, cv, swf, scatter, h


def estimate(A, B, G):
    A0 = np.asarray(A, float) - np.asarray(G, float)
    B0 = np.asarray(B, float) - np.asarray(G, float)
    A0 -= float(np.median(A0))
    B0 -= float(np.median(B0))

    p, u_base, v_base = _intensity_base(A0, B0)

    # Warp B by the smooth base field. Local patch residuals then measure
    # deviations from that quadratic field.
    As = nd.gaussian_filter(A0, 0.55, mode='nearest')
    Bs = nd.gaussian_filter(B0, 0.55, mode='nearest')
    Ub, Vb = _base_field(p, _X128, _Y128)
    Bw = nd.map_coordinates(Bs, [_Y128 + Vb, _X128 + Ub],
                            order=3, mode='nearest')

    ys, xs, snr = _detect_centers(A0)
    if ys.size < 3:
        return u_base, v_base

    hpatch = 4
    oy, ox = np.mgrid[-hpatch:hpatch + 1, -hpatch:hpatch + 1]
    oy = oy.ravel()
    ox = ox.ravel()
    L = oy.size

    Ap = As[ys[:, None] + oy[None, :], xs[:, None] + ox[None, :]]
    Ac = Ap - Ap.mean(axis=1, keepdims=True)
    normA = np.sqrt((Ac * Ac).sum(axis=1))
    validA = normA > 1e-7
    if not np.any(validA):
        return u_base, v_base
    ys = ys[validA]
    xs = xs[validA]
    snr = snr[validA]
    Ac = Ac[validA]
    normA = normA[validA]

    N = len(ys)
    R = 5
    bestc = np.full(N, -2.0, float)
    bestdy = np.zeros(N, int)
    bestdx = np.zeros(N, int)

    for dy in range(-R, R + 1):
        yy = ys[:, None] + dy + oy[None, :]
        for dx in range(-R, R + 1):
            xx = xs[:, None] + dx + ox[None, :]
            Bp = Bw[yy, xx]
            Bc = Bp - Bp.mean(axis=1, keepdims=True)
            normB = np.sqrt((Bc * Bc).sum(axis=1)) + 1e-12
            cc = (Ac * Bc).sum(axis=1) / (normA * normB + 1e-12)
            upd = cc > bestc
            if np.any(upd):
                bestc[upd] = cc[upd]
                bestdy[upd] = dy
                bestdx[upd] = dx

    keep = ((bestc > 0.30) &
            (np.abs(bestdy) < R) & (np.abs(bestdx) < R))
    if int(keep.sum()) < 3:
        return u_base, v_base

    ys = ys[keep]
    xs = xs[keep]
    snr = snr[keep]
    Ac = Ac[keep]
    normA = normA[keep]
    bestc = bestc[keep]
    qy = bestdy[keep].astype(float)
    qx = bestdx[keep].astype(float)
    N = len(ys)

    Bw_s = nd.spline_filter(Bw, order=3, mode='nearest')
    gyB, gxB = np.gradient(Bw)
    gx_s = nd.spline_filter(gxB, order=3, mode='nearest')
    gy_s = nd.spline_filter(gyB, order=3, mode='nearest')

    base_y = (ys[:, None] + oy[None, :]).astype(float)
    base_x = (xs[:, None] + ox[None, :]).astype(float)
    rmsA = np.sqrt((Ac * Ac).sum(axis=1) / L) + 1e-9

    for _ in range(3):
        yy = (base_y + qy[:, None]).ravel()
        xx = (base_x + qx[:, None]).ravel()
        Bsm = nd.map_coordinates(
            Bw_s, [yy, xx], order=3, mode='nearest', prefilter=False
        ).reshape(N, L)
        Bc = Bsm - Bsm.mean(axis=1, keepdims=True)

        gx = nd.map_coordinates(
            gx_s, [yy, xx], order=3, mode='nearest', prefilter=False
        ).reshape(N, L)
        gy = nd.map_coordinates(
            gy_s, [yy, xx], order=3, mode='nearest', prefilter=False
        ).reshape(N, L)
        gx -= gx.mean(axis=1, keepdims=True)
        gy -= gy.mean(axis=1, keepdims=True)

        gain = (Bc * Ac).sum(axis=1) / ((Bc * Bc).sum(axis=1) + 1e-9)
        gain = np.clip(gain, 0.05, 8.0)
        r = Bc * gain[:, None] - Ac

        scale = np.maximum(0.65 * rmsA, 1e-6)
        wr = 1.0 / (1.0 + (r / scale[:, None]) ** 2)

        gx = gx * gain[:, None]
        gy = gy * gain[:, None]

        hxx = (wr * gx * gx).sum(axis=1)
        hxy = (wr * gx * gy).sum(axis=1)
        hyy = (wr * gy * gy).sum(axis=1)
        rx = (wr * gx * r).sum(axis=1)
        ry = (wr * gy * r).sum(axis=1)

        eps = 1e-3 * (hxx + hyy) + 1e-9
        hxx += eps
        hyy += eps
        det = hxx * hyy - hxy * hxy
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)

        dqx = -(hyy * rx - hxy * ry) / det
        dqy = -(hxx * ry - hxy * rx) / det
        dqx = np.clip(dqx, -0.6, 0.6)
        dqy = np.clip(dqy, -0.6, 0.6)

        qx += dqx
        qy += dqy
        qx = np.clip(qx, bestdx[keep] - 1.5, bestdx[keep] + 1.5)
        qy = np.clip(qy, bestdy[keep] - 1.5, bestdy[keep] + 1.5)

    # Final normalized correlation after subpixel refinement.
    yy = (base_y + qy[:, None]).ravel()
    xx = (base_x + qx[:, None]).ravel()
    Bsm = nd.map_coordinates(
        Bw_s, [yy, xx], order=3, mode='nearest', prefilter=False
    ).reshape(N, L)
    Bc = Bsm - Bsm.mean(axis=1, keepdims=True)
    normB = np.sqrt((Bc * Bc).sum(axis=1)) + 1e-12
    corr = (Ac * Bc).sum(axis=1) / (normA * normB + 1e-12)

    good = corr > 0.30
    if int(good.sum()) < 3:
        return u_base, v_base

    xs = xs[good]
    ys = ys[good]
    qx = qx[good]
    qy = qy[good]
    corr = np.clip(corr[good], 0.0, 1.0)
    snr = snr[good]

    wq = np.maximum(corr - 0.15, 0.0) ** 2
    wq *= np.clip(snr / 3.0, 0.25, 1.0)
    if float(wq.sum()) < 0.5:
        return u_base, v_base

    fit = _local_residual_fit(xs.astype(float), ys.astype(float),
                              qx, qy, wq)
    if fit is None:
        return u_base, v_base

    cu, cv, neff, scatter, _ = fit

    alpha_n = float(np.clip((neff - 2.0) / 7.0, 0.0, 1.0))
    alpha_s = float(np.clip((0.85 - scatter) / 0.65, 0.12, 1.0))
    alpha = alpha_n * alpha_s
    cmag = abs(cu) + abs(cv)
    if cmag > 1.5 and neff < 5.0:
        alpha *= max(0.0, 1.0 - (cmag - 1.5) / 2.5)

    return float(u_base + alpha * cu), float(v_base + alpha * cv)
