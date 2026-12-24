import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _masked(A, B, G):
    n0, n1 = A.shape
    if n0 % 8 or n1 % 8:
        return False
    eq = (A == G) & (B == G)
    blk = eq.reshape(n0 // 8, 8, n1 // 8, 8).all(axis=(1, 3))
    if float(blk.mean()) < 0.28:
        return False
    tr = 0.0
    if blk.shape[0] > 1:
        tr += float(np.mean(blk[1:, :] != blk[:-1, :]))
    if blk.shape[1] > 1:
        tr += float(np.mean(blk[:, 1:] != blk[:, :-1]))
    return 0.5 * tr > 0.16


def _points(R):
    S = nd.gaussian_filter(np.asarray(R, dtype=float), 0.65)
    S = S - nd.gaussian_filter(S, 3.2)
    med = float(np.median(S))
    mad = float(np.median(np.abs(S - med))) * 1.4826 + 1e-9
    hi = float(np.percentile(S, 99.5))
    if hi - med < 2.2 * mad:
        return np.zeros((0, 3), dtype=float)
    thr = med + max(3.0 * mad, 0.16 * (hi - med))
    mx = nd.maximum_filter(S, size=3)
    ys, xs = np.nonzero((S >= mx) & (S > thr))
    if ys.size == 0:
        return np.zeros((0, 3), dtype=float)
    h, w = S.shape
    gy, gx = np.mgrid[-2:3, -2:3].astype(float)
    rw = np.exp(-(gx * gx + gy * gy) / 4.5)
    out = []
    for y0, x0 in zip(ys, xs):
        if y0 < 2 or x0 < 2 or y0 >= h - 2 or x0 >= w - 2:
            continue
        P = S[y0 - 2:y0 + 3, x0 - 2:x0 + 3] - med
        Wp = np.maximum(P, 0.0) * rw
        sw = float(Wp.sum())
        if sw <= 1e-12:
            continue
        dx = float((Wp * gx).sum() / sw)
        dy = float((Wp * gy).sum() / sw)
        amp = float(S[y0, x0] - med)
        out.append((x0 + dx, y0 + dy, amp))
    if not out:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(out, dtype=float)


def _affine(A, B, G):
    n0, n1 = A.shape
    W = min(72, n0, n1)
    if W % 2:
        W -= 1
    k0 = (n0 - W) // 2
    k1 = (n1 - W) // 2
    ra = (A - G)[k0:k0 + W, k1:k1 + W].copy()
    rb = (B - G)[k0:k0 + W, k1:k1 + W].copy()
    ra -= float(ra.mean())
    rb -= float(rb.mean())

    Y, X = np.mgrid[:W, :W].astype(float)
    c = (W - 1) * 0.5
    dx, dy = X - c, Y - c
    r2 = dx * dx + dy * dy
    xn, yn = dx / 10.0, dy / 10.0

    aa = nd.gaussian_filter(ra, 1.35)
    bb = nd.gaussian_filter(rb, 1.35)
    wi = np.exp(-r2 / (2.0 * 11.0 * 11.0))
    sw = float(wi.sum()) + 1e-12
    aa = (aa - float((aa * wi).sum()) / sw) * wi
    bb = (bb - float((bb * wi).sum()) / sw) * wi
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    mid = W // 2
    R = min(10, mid - 3)
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    pj, pi = np.unravel_index(np.argmax(S), S.shape)
    oy = _p3(S[pj - 1, pi], S[pj, pi], S[pj + 1, pi]) if 0 < pj < S.shape[0] - 1 else 0.0
    ox = _p3(S[pj, pi - 1], S[pj, pi], S[pj, pi + 1]) if 0 < pi < S.shape[1] - 1 else 0.0
    u0 = float(np.clip((pi - R) + ox, -8.5, 8.5))
    v0 = float(np.clip((pj - R) + oy, -8.5, 8.5))

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)
    eye = np.eye(6)
    for sg, swidth, iters in ((1.35, 11.0, 5), (0.70, 9.0, 5), (0.0, 8.0, 4)):
        if sg > 0.0:
            a = nd.gaussian_filter(ra, sg)
            b = nd.gaussian_filter(rb, sg)
        else:
            a, b = ra, rb
        w0 = np.exp(-r2 / (2.0 * swidth * swidth))
        order = 1 if sg > 1.0 else 3
        for _ in range(iters):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            xa, ya = X - 0.5 * U, Y - 0.5 * V
            xb, yb = X + 0.5 * U, Y + 0.5 * V
            aw = nd.map_coordinates(a, [ya, xa], order=order, mode='constant', cval=0.0)
            bw = nd.map_coordinates(b, [yb, xb], order=order, mode='constant', cval=0.0)
            gaY, gaX = np.gradient(aw)
            gbY, gbX = np.gradient(bw)
            gx = 0.5 * (gaX + gbX)
            gy = 0.5 * (gaY + gbY)
            r = bw - aw
            ins = ((xa >= 0.0) & (xa <= W - 1.0) &
                   (ya >= 0.0) & (ya <= W - 1.0) &
                   (xb >= 0.0) & (xb <= W - 1.0) &
                   (yb >= 0.0) & (yb <= W - 1.0))
            den = float((w0 * ins).sum()) + 1e-12
            sc = float(np.sqrt(((w0 * ins) * r * r).sum() / den)) + 1e-9
            ww = w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)
            J = np.stack([gx, gx * xn, gx * yn, gy, gy * xn, gy * yn], axis=-1).reshape(-1, 6)
            wf = ww.reshape(-1)
            H = J.T @ (J * wf[:, None])
            gv = J.T @ (wf * r.reshape(-1))
            H = 0.5 * (H + H.T)
            H = H + eye * (1e-4 * float(np.trace(H)) + 1e-12)
            try:
                dp = -np.linalg.solve(H, gv)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, gv, rcond=None)[0]
            if not np.all(np.isfinite(dp)):
                break
            limt = 1.5 if sg > 0.9 else 0.7
            lima = 0.7 if sg > 0.9 else 0.4
            dp[0] = np.clip(dp[0], -limt, limt)
            dp[3] = np.clip(dp[3], -limt, limt)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -lima, lima)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 2e-3 and float(np.max(np.abs(dp[[1, 2, 4, 5]]))) < 2e-3:
                break
    return p, ra, rb, W, c


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    if _masked(A, B, G):
        return 0.0, 0.0

    p, ra, rb, W, c = _affine(A, B, G)
    u0, v0 = float(p[0]), float(p[3])
    L11, L12 = p[1] / 10.0, p[2] / 10.0
    L21, L22 = p[4] / 10.0, p[5] / 10.0
    L = np.array([[L11, L12], [L21, L22]], dtype=float)
    Mminus = np.eye(2) - 0.5 * L
    Mplus = np.eye(2) + 0.5 * L
    try:
        invM = np.linalg.inv(Mminus)
    except np.linalg.LinAlgError:
        invM = np.eye(2)
    try:
        invP = np.linalg.inv(Mplus)
    except np.linalg.LinAlgError:
        invP = np.eye(2)

    PA = _points(ra)
    PB = _points(rb)

    center_flow = invM @ np.array([u0, v0], dtype=float)
    if len(PA) < 3 or len(PB) < 3:
        return float(np.clip(center_flow[0], -12.0, 12.0)), float(
            np.clip(center_flow[1], -12.0, 12.0))

    ax, ay = PA[:, 0], PA[:, 1]
    bx, by = PB[:, 0], PB[:, 1]
    qax, qay = ax - c, ay - c
    qbx, qby = bx - c, by - c

    # Forward start-displacement prediction for A particles.
    rhsx = u0 + L11 * qax + L12 * qay
    rhsy = v0 + L21 * qax + L22 * qay
    dfx = invM[0, 0] * rhsx + invM[0, 1] * rhsy
    dfy = invM[1, 0] * rhsx + invM[1, 1] * rhsy
    px = ax + dfx
    py = ay + dfy

    # Backward prediction for B particles, using the negated affine field.
    rbx = -u0 - L11 * qbx - L12 * qby
    rby = -v0 - L21 * qbx - L22 * qby
    drx = invP[0, 0] * rbx + invP[0, 1] * rby
    dry = invP[1, 0] * rbx + invP[1, 1] * rby
    ex = bx + drx
    ey = by + dry

    # Mutual nearest matching under the affine prediction.
    d2f = (bx[None, :] - px[:, None]) ** 2 + (by[None, :] - py[:, None]) ** 2
    jf = np.argmin(d2f, axis=1)
    dfirst = np.sqrt(d2f[np.arange(len(PA)), jf])

    d2b = (ax[None, :] - ex[:, None]) ** 2 + (ay[None, :] - ey[:, None]) ** 2
    ib = np.argmin(d2b, axis=1)
    dbest = np.sqrt(d2b[np.arange(len(PB)), ib])

    rad = 3.1
    ii = []
    jj = []
    ww = []
    for i in range(len(PA)):
        j = int(jf[i])
        if dfirst[i] <= rad and dbest[j] <= rad and int(ib[j]) == i:
            w1 = 1.0 / (1.0 + (dfirst[i] / 1.45) ** 2)
            w2 = 1.0 / (1.0 + (dbest[j] / 1.45) ** 2)
            ii.append(i)
            jj.append(j)
            ww.append(w1 * w2)

    if len(ii) < 3:
        return float(np.clip(center_flow[0], -12.0, 12.0)), float(
            np.clip(center_flow[1], -12.0, 12.0))

    ii = np.asarray(ii, dtype=int)
    jj = np.asarray(jj, dtype=int)
    ww = np.asarray(ww, dtype=float)
    mxp = 0.5 * (ax[ii] + bx[jj])
    myp = 0.5 * (ay[ii] + by[jj])
    mxr = mxp - c
    myr = myp - c
    adx = bx[jj] - ax[ii]
    ady = by[jj] - ay[ii]
    upx = u0 + L11 * mxr + L12 * myr
    upy = v0 + L21 * mxr + L22 * myr
    resx = adx - upx
    resy = ady - upy

    # Adaptive kernel bandwidth from the local matched-pair density.
    inside = (mxr * mxr + myr * myr) < (26.0 * 26.0)
    cnt = max(int(np.count_nonzero(inside)), 2)
    dens = cnt / (np.pi * 26.0 * 26.0)
    h = float(np.clip(np.sqrt(14.0 / (np.pi * dens)), 6.0, 20.0))

    offs = np.arange(-4.5, 5.0, 1.0)
    sx = np.repeat(offs[None, :], 10, axis=0).reshape(-1)
    sy = np.repeat(offs[:, None], 10, axis=1).reshape(-1)

    # Map each central start pixel to its affine midpoint.
    qx0 = sx.ravel()
    qy0 = sy.ravel()
    tx0 = u0 + L11 * qx0 + L12 * qy0
    ty0 = v0 + L21 * qx0 + L22 * qy0
    dsx = invM[0, 0] * tx0 + invM[0, 1] * ty0
    dsy = invM[1, 0] * tx0 + invM[1, 1] * ty0
    txm = qx0 + 0.5 * dsx
    tym = qy0 + 0.5 * dsy

    d2t = ((txm[:, None] - mxr[None, :]) ** 2 +
           (tym[:, None] - myr[None, :]) ** 2)
    K = np.exp(-d2t / (2.0 * h * h)) * ww[None, :]
    ss = K.sum(axis=1) + 1e-12
    rx = (K @ resx) / ss
    ry = (K @ resy) / ss

    # Two robust reweighting passes suppress mismatched particle pairs.
    for _ in range(2):
        dd = np.sqrt((resx[None, :] - rx[:, None]) ** 2 +
                     (resy[None, :] - ry[:, None]) ** 2)
        K2 = K / (1.0 + (dd / 0.80) ** 2)
        s2 = K2.sum(axis=1) + 1e-12
        rx = (K2 @ resx) / s2
        ry = (K2 @ resy) / s2

    uaff = u0 + L11 * txm + L12 * tym
    vaff = v0 + L21 * txm + L22 * tym
    uu = float(np.mean(uaff + rx))
    vv = float(np.mean(vaff + ry))
    if not np.isfinite(uu) or not np.isfinite(vv):
        uu, vv = float(center_flow[0]), float(center_flow[1])
    return float(np.clip(uu, -12.0, 12.0)), float(np.clip(vv, -12.0, 12.0))
