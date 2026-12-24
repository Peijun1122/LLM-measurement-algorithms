import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _phase_shift(ac, bc, sigma=12.0, R=11):
    n = ac.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sigma * sigma))
    aa = ac * win
    bb = bc * win
    aa -= aa.mean()
    bb -= bb.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v = (j - R) + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(u), float(v)


def _detect(img):
    s = nd.gaussian_filter(img, 0.8, mode='nearest')
    lo = nd.gaussian_filter(img, 2.4, mode='nearest')
    det = s - lo

    c0, c1 = 20, 108
    sub = det[c0:c1, c0:c1]
    med = float(np.median(sub))
    sig = 1.4826 * float(np.median(np.abs(sub - med))) + 1e-6
    mx = nd.maximum_filter(sub, size=3, mode='nearest')
    mask = (sub >= mx) & (sub > med + 2.8 * sig) & (sub > 0.0)
    yy, xx = np.nonzero(mask)
    if yy.size == 0:
        return (np.zeros(0), np.zeros(0), np.zeros(0))

    vals = sub[yy, xx]
    if vals.size > 700:
        keep = np.argpartition(vals, -700)[-700:]
        yy, xx, vals = yy[keep], xx[keep], vals[keep]

    ys = yy + c0
    xs = xx + c0

    off = np.arange(-2, 3)
    oy, ox = np.meshgrid(off, off, indexing='ij')
    ygrid = ys[:, None, None] + oy[None, :, :]
    xgrid = xs[:, None, None] + ox[None, :, :]
    patch = s[ygrid, xgrid]

    flat = patch.reshape(patch.shape[0], 25)
    base = np.percentile(flat, 20, axis=1)
    w = np.maximum(patch - base[:, None, None], 0.0)
    sw = w.sum(axis=(1, 2))

    cx = xs + (w * ox[None, :, :]).sum(axis=(1, 2)) / (sw + 1e-12)
    cy = ys + (w * oy[None, :, :]).sum(axis=(1, 2)) / (sw + 1e-12)
    good = sw > 1e-8
    cx = np.where(good, cx, xs)
    cy = np.where(good, cy, ys)
    return cx.astype(float), cy.astype(float), vals.astype(float)


def _point_hist_shift(ax, ay, bx, by, center=63.5):
    ra2 = (ax - center) ** 2 + (ay - center) ** 2
    rb2 = (bx - center) ** 2 + (by - center) ** 2
    sa = ra2 <= 16.0 ** 2
    sb = rb2 <= 30.0 ** 2
    if sa.sum() < 4 or sb.sum() < 4:
        return None

    xa, ya = ax[sa], ay[sa]
    xb, yb = bx[sb], by[sb]

    dx = xb[None, :] - xa[:, None]
    dy = yb[None, :] - ya[:, None]
    mask = (np.abs(dx) <= 8.5) & (np.abs(dy) <= 8.5)
    if mask.sum() < 8:
        return None

    wa = np.exp(-((xa - center) ** 2 + (ya - center) ** 2) /
                (2.0 * 12.0 * 12.0))
    ww = np.broadcast_to(wa[:, None], dx.shape)

    H, xe, ye = np.histogram2d(
        dx[mask].ravel(), dy[mask].ravel(), bins=34,
        range=[[-8.5, 8.5], [-8.5, 8.5]],
        weights=ww[mask].ravel()
    )
    Hs = nd.gaussian_filter(H, 0.75, mode='nearest')
    med = float(np.median(Hs))
    mad = 1.4826 * float(np.median(np.abs(Hs - med))) + 1e-9
    if float(Hs.max()) < med + 2.5 * mad:
        return None

    i, j = np.unravel_index(np.argmax(Hs), Hs.shape)
    ux = 0.5 * (xe[i] + xe[i + 1])
    vy = 0.5 * (ye[j] + ye[j + 1])

    sel = mask & (np.abs(dx - ux) < 1.25) & (np.abs(dy - vy) < 1.25)
    if sel.sum() < 4:
        return None
    w = ww[sel]
    sw = w.sum() + 1e-12
    u = float((w * dx[sel]).sum() / sw)
    v = float((w * dy[sel]).sum() / sw)
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    if abs(u) > 9.0 or abs(v) > 9.0:
        return None
    return u, v


def _predict_from_pairs(qx, qy, mx, my, du, dv, k=6):
    nq = len(qx)
    n = len(mx)
    if nq == 0:
        return np.zeros(0), np.zeros(0)
    if n == 0:
        return np.zeros(nq), np.zeros(nq)

    D2 = ((qx[:, None] - mx[None, :]) ** 2 +
          (qy[:, None] - my[None, :]) ** 2)
    kk = min(k, n)
    if n > kk:
        idx = np.argpartition(D2, kk - 1, axis=1)[:, :kk]
    else:
        idx = np.broadcast_to(np.arange(n), (nq, n))
    d2 = np.take_along_axis(D2, idx, axis=1)
    w = 1.0 / (d2 + 3.0)
    sw = w.sum(axis=1) + 1e-12
    pu = (w * du[idx]).sum(axis=1) / sw
    pv = (w * dv[idx]).sum(axis=1) / sw
    return pu, pv


def _match(ax, ay, bx, by, pu, pv, R, avail_b):
    ib = np.nonzero(avail_b)[0]
    if ax.size == 0 or ib.size == 0:
        return np.zeros(0, int), np.zeros(0, int)

    xb = bx[ib]
    yb = by[ib]
    dx = xb[None, :] - (ax[:, None] + pu[:, None])
    dy = yb[None, :] - (ay[:, None] + pv[:, None])
    D2 = dx * dx + dy * dy
    D2[D2 > R * R] = np.inf

    row = np.argmin(D2, axis=1)
    rowmin = D2[np.arange(ax.size), row]
    col = np.argmin(D2, axis=0)

    ok = np.isfinite(rowmin)
    mutual = np.zeros(ax.size, dtype=bool)
    mutual[ok] = (col[row[ok]] == np.nonzero(ok)[0])
    ii = np.nonzero(mutual)[0]
    jj = row[ii]
    return ii, ib[jj]


def _clean_pairs(mx, my, du, dv):
    n = mx.size
    if n < 3:
        keep = (np.abs(du) < 11.5) & (np.abs(dv) < 11.5)
        return mx[keep], my[keep], du[keep], dv[keep]

    kk = min(6, n - 1)
    D2 = ((mx[:, None] - mx[None, :]) ** 2 +
          (my[:, None] - my[None, :]) ** 2)
    np.fill_diagonal(D2, np.inf)
    idx = np.argpartition(D2, kk - 1, axis=1)[:, :kk]
    mdu = np.median(du[idx], axis=1)
    mdv = np.median(dv[idx], axis=1)
    dev = np.sqrt((du - mdu) ** 2 + (dv - mdv) ** 2)
    meddev = float(np.median(dev))
    thr = max(2.5, 3.5 * meddev + 0.5)
    keep = ((dev < thr) & (np.abs(du) < 11.5) & (np.abs(dv) < 11.5))
    return mx[keep], my[keep], du[keep], dv[keep]


def _local_affine(qx, qy, mx, my, du, dv, K=16):
    n = mx.size
    if n == 0:
        return None
    d2 = (mx - qx) ** 2 + (my - qy) ** 2

    if n == 1:
        return float(du[0]), float(dv[0]), 0.0

    kk = min(K, n)
    if n > kk:
        dk2 = float(np.partition(d2, kk - 1)[kk - 1])
    else:
        dk2 = float(np.max(d2))
    h = max(4.5, np.sqrt(max(dk2, 1e-6)) * 0.95)

    w = np.exp(-d2 / (2.0 * h * h))
    sw = float(w.sum()) + 1e-12

    if n < 5:
        u = float((w * du).sum() / sw)
        v = float((w * dv).sum() / sw)
        res = np.sqrt((du - u) ** 2 + (dv - v) ** 2)
        return u, v, float(np.median(res))

    X = (mx - qx) / h
    Y = (my - qy) / h
    B = np.stack([np.ones_like(X), X, Y], axis=1)

    ww = w.copy()
    cu = np.zeros(3)
    cv = np.zeros(3)
    for it in range(3):
        H = B.T @ (B * ww[:, None])
        tr = float(np.trace(H)) / 3.0 + 1e-12
        H += np.diag([1e-9 * tr, 1e-4 * tr, 1e-4 * tr])
        H += np.eye(3) * 1e-13
        try:
            cu = np.linalg.solve(H, B.T @ (ww * du))
            cv = np.linalg.solve(H, B.T @ (ww * dv))
        except np.linalg.LinAlgError:
            u = float((w * du).sum() / sw)
            v = float((w * dv).sum() / sw)
            return u, v, 0.5
        ru = du - B @ cu
        rv = dv - B @ cv
        res = np.sqrt(ru * ru + rv * rv)
        sc = max(1.4826 * float(np.median(res)), 0.06)
        ww = w / (1.0 + (res / (2.5 * sc)) ** 2)

    ru = du - B @ cu
    rv = dv - B @ cv
    res = np.sqrt(ru * ru + rv * rv)
    return float(cu[0]), float(cv[0]), float(np.median(res))


def _fit_quad(a, b, p, x, y, xn, yn, sw, iters, order):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    B0 = np.ones_like(xn)
    B1 = xn
    B2 = yn
    B3 = xn * xn
    B4 = xn * yn
    B5 = yn * yn
    Bf = np.stack([B0, B1, B2, B3, B4, B5], axis=-1).reshape(-1, 6)

    w0 = np.exp(-(x * x + y * y) / (2.0 * sw * sw))
    wsum = float(w0.sum()) + 1e-12
    p = p.copy()

    for _ in range(iters):
        u = (p[0] * B0 + p[1] * B1 + p[2] * B2 +
             p[3] * B3 + p[4] * B4 + p[5] * B5)
        v = (p[6] * B0 + p[7] * B1 + p[8] * B2 +
             p[9] * B3 + p[10] * B4 + p[11] * B5)

        bw = nd.map_coordinates(b, [Y + v, X + u], order=order,
                                mode='nearest')
        r = bw - a
        sc = np.sqrt(float((w0 * r * r).sum()) / wsum) + 1e-5
        w = w0 / (1.0 + (r / (2.6 * sc)) ** 2)

        gya, gxa = np.gradient(a)
        gyb, gxb = np.gradient(bw)
        gx = (0.5 * (gxa + gxb)).ravel()
        gy = (0.5 * (gya + gyb)).ravel()

        J = np.empty((gx.size, 12), dtype=float)
        J[:, :6] = gx[:, None] * Bf
        J[:, 6:] = gy[:, None] * Bf

        wr = w.ravel()
        rr = r.ravel()
        H = J.T @ (J * wr[:, None])
        g = J.T @ (wr * rr)

        tr = float(np.trace(H)) / 12.0 + 1e-12
        d = np.array([1e-7, 2e-4, 2e-4, 1.5e-3, 4e-3, 1.5e-3])
        d = np.concatenate([d, d]) * tr
        H += np.diag(d) + np.eye(12) * (1e-11 * tr + 1e-15)

        try:
            dp = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break

        dp[0] = np.clip(dp[0], -0.8, 0.8)
        dp[6] = np.clip(dp[6], -0.8, 0.8)
        dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.5, 0.5)
        dp[[3, 4, 5, 9, 10, 11]] = np.clip(
            dp[[3, 4, 5, 9, 10, 11]], -0.7, 0.7)

        p += dp
        p[0] = np.clip(p[0], -11.5, 11.5)
        p[6] = np.clip(p[6], -11.5, 11.5)
        p[[1, 2, 7, 8]] = np.clip(p[[1, 2, 7, 8]], -18.0, 18.0)
        p[[3, 4, 5, 9, 10, 11]] = np.clip(
            p[[3, 4, 5, 9, 10, 11]], -30.0, 30.0)

        if (abs(dp[0]) + abs(dp[6]) < 1.5e-3 and
                np.max(np.abs(dp[[1, 2, 7, 8]])) < 3e-3):
            break
    return p


def _quad_fallback(a, b, u0, v0):
    n = 64
    k = (a.shape[0] - n) // 2
    ac = a[k:k + n, k:k + n]
    bc = b[k:k + n, k:k + n]

    Y, X = np.mgrid[:n, :n].astype(float)
    x = X + k - 63.5
    y = Y + k - 63.5
    S = 12.0
    xn = x / S
    yn = y / S

    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    for sg, sw, iters, order in ((1.5, 10.0, 6, 1),
                                 (0.75, 9.0, 5, 1),
                                 (0.0, 8.0, 5, 3)):
        aa = nd.gaussian_filter(ac, sg, mode='nearest') if sg > 0 else ac
        bb = nd.gaussian_filter(bc, sg, mode='nearest') if sg > 0 else bc
        p = _fit_quad(aa, bb, p, x, y, xn, yn, sw, iters, order)

    f = 8.25 / (S * S)
    u = float(p[0] + f * (p[3] + p[5]))
    v = float(p[6] + f * (p[9] + p[11]))
    return u, v


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a = A - G
    b = B - G
    q = np.concatenate([a.ravel(), b.ravel()])
    med = float(np.median(q))
    a -= med
    b -= med
    sc = 1.4826 * float(np.median(np.abs(q - med))) + 1e-9
    a /= sc
    b /= sc

    k64 = (a.shape[0] - 64) // 2
    ac = a[k64:k64 + 64, k64:k64 + 64]
    bc = b[k64:k64 + 64, k64:k64 + 64]
    u_phase, v_phase = _phase_shift(
        nd.gaussian_filter(ac, 0.9, mode='nearest'),
        nd.gaussian_filter(bc, 0.9, mode='nearest'),
        sigma=12.0, R=11
    )

    ax, ay, av = _detect(a)
    bx, by, bv = _detect(b)

    hist = _point_hist_shift(ax, ay, bx, by)
    if hist is None:
        u0, v0 = u_phase, v_phase
        r_first = 7.5
    else:
        u0, v0 = hist
        r_first = 6.0

    center = 63.5
    ra = np.sqrt((ax - center) ** 2 + (ay - center) ** 2)

    used_a = np.zeros(ax.size, dtype=bool)
    avail_b = np.ones(bx.size, dtype=bool)

    mx = np.zeros(0)
    my = np.zeros(0)
    mdu = np.zeros(0)
    mdv = np.zeros(0)

    mx_c = my_c = mdu_c = mdv_c = np.zeros(0)

    stages = ((14.0, r_first), (24.0, 4.5), (34.0, 3.6))

    for r_hi, R in stages:
        sel = (~used_a) & (ra <= r_hi)
        if not np.any(sel):
            continue
        qa_x = ax[sel]
        qa_y = ay[sel]

        if mx_c.size > 0:
            pu, pv = _predict_from_pairs(qa_x, qa_y, mx_c, my_c,
                                         mdu_c, mdv_c, k=6)
        else:
            pu = np.full(qa_x.size, u0)
            pv = np.full(qa_y.size, v0)

        ii, jj = _match(qa_x, qa_y, bx, by, pu, pv, R, avail_b)
        if ii.size == 0:
            continue

        ids_a = np.nonzero(sel)[0][ii]
        used_a[ids_a] = True
        avail_b[jj] = False

        mx = np.concatenate([mx, ax[ids_a]])
        my = np.concatenate([my, ay[ids_a]])
        mdu = np.concatenate([mdu, bx[jj] - ax[ids_a]])
        mdv = np.concatenate([mdv, by[jj] - ay[ids_a]])

        mx_c, my_c, mdu_c, mdv_c = _clean_pairs(mx, my, mdu, mdv)

    rc = np.sqrt((mx_c - center) ** 2 + (my_c - center) ** 2)
    n_near = int(np.sum(rc <= 30.0))

    use_fallback = (mx_c.size < 8 or n_near < 5)

    u_c = v_c = 0.0
    res_center = 9.0

    if not use_fallback:
        half = np.sqrt(8.25 * 3.0)
        nodes = center + half * np.array(
            [-0.7745966692414834, 0.0, 0.7745966692414834]
        )
        w1 = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]) / 2.0
        w2 = w1[:, None] * w1[None, :]

        U = np.zeros((3, 3))
        V = np.zeros((3, 3))
        RES = np.full((3, 3), 9.0)

        for jy in range(3):
            for ix in range(3):
                fit = _local_affine(
                    nodes[ix], nodes[jy], mx_c, my_c, mdu_c, mdv_c, K=16
                )
                if fit is None:
                    use_fallback = True
                    break
                U[jy, ix], V[jy, ix], RES[jy, ix] = fit
            if use_fallback:
                break

        if not use_fallback:
            u_c = float((U * w2).sum())
            v_c = float((V * w2).sum())
            res_center = float(RES[1, 1])
            if (not np.isfinite(u_c)) or (not np.isfinite(v_c)):
                use_fallback = True
            elif res_center > 0.9:
                use_fallback = True
            elif abs(u_c) > 10.0 or abs(v_c) > 10.0:
                use_fallback = True

    if use_fallback:
        u_c, v_c = _quad_fallback(a, b, u_phase, v_phase)

    return float(u_c), float(v_c)
