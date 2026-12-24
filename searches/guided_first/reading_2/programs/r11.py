import numpy as np
from scipy import ndimage as nd


_S = 12.0
_C = 63.5
_Q10 = 8.25 / (_S * _S)


def _parabola(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _feature(F, G):
    d = F - G
    small = nd.gaussian_filter(d, 0.75, mode='nearest')
    large = nd.gaussian_filter(d, 2.7, mode='nearest')
    r = small - large
    med = float(np.median(r))
    mad = 1.4826 * float(np.median(np.abs(r - med))) + 1e-12
    pos = np.maximum(r - med - 0.45 * mad, 0.0)

    thr = med + 3.0 * mad
    mx = nd.maximum_filter(r, size=3, mode='nearest')
    ys, xs = np.where((r == mx) & (r > thr))
    keep = (xs >= 4) & (xs < 124) & (ys >= 4) & (ys < 124)
    ys = ys[keep]
    xs = xs[keep]

    pts = []
    for y, x in zip(ys, xs):
        dx = _parabola(r[y, x - 1], r[y, x], r[y, x + 1])
        dy = _parabola(r[y - 1, x], r[y, x], r[y + 1, x])
        amp = float(max(r[y, x] - med, 1e-12))
        pts.append((x + dx, y + dy, amp))

    if len(pts) > 550:
        pts.sort(key=lambda z: z[2], reverse=True)
        pts = pts[:550]
    if not pts:
        pts = np.zeros((0, 3), dtype=float)
    else:
        pts = np.asarray(pts, dtype=float)
    return pts, pos


def _translation(fa, fb):
    # Fallback: windowed cross-correlation of the positive particle feature.
    a = fa[32:96, 32:96]
    b = fb[32:96, 32:96]
    n = 64
    Y, X = np.mgrid[:n, :n].astype(float)
    c = 31.5
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 12.0 * 12.0))
    aa = (a - float(a.mean())) * w
    bb = (b - float(b.mean())) * w
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    mid = n // 2
    R = 10
    sub = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    jj = mid - R + j
    ii = mid - R + i
    u = float(i - R)
    v = float(j - R)
    if 0 < ii < n - 1:
        u += _parabola(corr[jj, ii - 1], corr[jj, ii], corr[jj, ii + 1])
    if 0 < jj < n - 1:
        v += _parabola(corr[jj - 1, ii], corr[jj, ii], corr[jj + 1, ii])
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def _modes(pa, pb, fallback):
    if len(pa) == 0 or len(pb) == 0:
        return [fallback]

    ra = (pa[:, 0] - _C) ** 2 + (pa[:, 1] - _C) ** 2
    rb = (pb[:, 0] - _C) ** 2 + (pb[:, 1] - _C) ** 2
    ax = pa[ra < 52.0 * 52.0]
    bx = pb[rb < 52.0 * 52.0]
    if len(ax) == 0 or len(bx) == 0:
        return [fallback]

    dx = bx[None, :, 0] - ax[:, None, 0]
    dy = bx[None, :, 1] - ax[:, None, 1]
    mask = (np.abs(dx) <= 9.25) & (np.abs(dy) <= 9.25)
    if not np.any(mask):
        return [fallback]

    wa = np.sqrt(np.maximum(ax[:, 2], 1e-12))
    wb = np.sqrt(np.maximum(bx[:, 2], 1e-12))
    ww = wa[:, None] * wb[None, :]
    dxm = dx[mask]
    dym = dy[mask]
    wwm = ww[mask]

    step = 0.5
    origin = -9.75
    nb = 39
    ix = np.floor((dxm - origin) / step).astype(int)
    iy = np.floor((dym - origin) / step).astype(int)
    ok = (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb)
    ix = ix[ok]
    iy = iy[ok]
    dxm = dxm[ok]
    dym = dym[ok]
    wwm = wwm[ok]
    if len(ix) == 0:
        return [fallback]

    H = np.zeros((nb, nb), dtype=float)
    np.add.at(H, (iy, ix), wwm)
    Hs = nd.gaussian_filter(H, 0.85, mode='nearest')
    lmax = nd.maximum_filter(Hs, size=3, mode='nearest')
    cand = np.where((Hs == lmax) & (Hs > 0.0))
    if len(cand[0]) == 0:
        return [fallback]

    values = Hs[cand]
    order = np.argsort(values)[::-1]
    modes = []
    for k in order[:40]:
        cy = origin + (cand[0][k] + 0.5) * step
        cx = origin + (cand[1][k] + 0.5) * step
        near = ((dxm - cx) ** 2 + (dym - cy) ** 2) < 1.1 * 1.1
        if not np.any(near):
            continue
        wn = wwm[near]
        sw = float(wn.sum()) + 1e-15
        ux = float((wn * dxm[near]).sum() / sw)
        vy = float((wn * dym[near]).sum() / sw)
        good = True
        for old in modes:
            if (ux - old[0]) ** 2 + (vy - old[1]) ** 2 < 1.4 * 1.4:
                good = False
                break
        if good:
            modes.append((ux, vy))
            if len(modes) >= 7:
                break

    if not modes:
        modes = [fallback]
    elif len(modes) < 7:
        modes.append(fallback)
    return modes[:7]


def _eval(p, xy):
    x = (xy[:, 0] - _C) / _S
    y = (xy[:, 1] - _C) / _S
    u = p[0, 0] + p[0, 1] * x + p[0, 2] * y + p[0, 3] * x * x + p[0, 4] * x * y + p[0, 5] * y * y
    v = p[1, 0] + p[1, 1] * x + p[1, 2] * y + p[1, 3] * x * x + p[1, 4] * x * y + p[1, 5] * y * y
    return u, v


def _fit(pos, disp, weight, full):
    n = len(pos)
    x = (pos[:, 0] - _C) / _S
    y = (pos[:, 1] - _C) / _S
    cols = [np.ones(n), x, y]
    if full:
        cols.extend([x * x, x * y, y * y])
    J = np.column_stack(cols)
    m = J.shape[1]
    w = weight.copy()
    coefs = np.zeros((2, m), dtype=float)

    for _ in range(3):
        H = J.T @ (J * w[:, None])
        ru = J.T @ (w * disp[:, 0])
        rv = J.T @ (w * disp[:, 1])
        tr = float(np.trace(H)) + 1e-12
        reg = np.ones(m)
        if m > 1:
            reg[1:3] = 0.25
        if m > 3:
            reg[3:] = 2.0
        H = H + np.diag(1e-5 * tr * reg) + np.eye(m) * 1e-10
        try:
            coefs[0, :m] = np.linalg.solve(H, ru)
            coefs[1, :m] = np.linalg.solve(H, rv)
        except np.linalg.LinAlgError:
            coefs[0, :m] = np.linalg.lstsq(H, ru, rcond=None)[0]
            coefs[1, :m] = np.linalg.lstsq(H, rv, rcond=None)[0]
        resu = disp[:, 0] - J @ coefs[0, :m]
        resv = disp[:, 1] - J @ coefs[1, :m]
        er = np.sqrt(resu * resu + resv * resv)
        sc = 1.4826 * float(np.median(er)) + 0.12
        robust = 1.0 / (1.0 + (er / (2.4 * sc)) ** 2)
        w = weight * robust

    p = np.zeros((2, 6), dtype=float)
    p[0, :m] = coefs[0, :m]
    p[1, :m] = coefs[1, :m]
    return p


def _track(pa, pb, d0):
    if len(pa) < 3 or len(pb) < 3:
        p = np.zeros((2, 6), dtype=float)
        p[0, 0], p[1, 0] = d0
        return p, 0

    p = np.zeros((2, 6), dtype=float)
    p[0, 0], p[1, 0] = d0
    axy = pa[:, :2]
    bxy = pb[:, :2]
    nb = len(pb)
    last_n = 0

    for it, gate in enumerate((3.4, 2.5, 1.9, 1.45, 1.15, 0.95)):
        du, dv = _eval(p, axy)
        pred = np.column_stack((axy[:, 0] + du, axy[:, 1] + dv))
        dx = pred[:, 0][:, None] - bxy[None, :, 0]
        dy = pred[:, 1][:, None] - bxy[None, :, 1]
        D = dx * dx + dy * dy
        jj = np.argmin(D, axis=1)
        min_a = np.sqrt(D[np.arange(len(pa)), jj])

        dub, dvb = _eval(p, bxy)
        predb = np.column_stack((bxy[:, 0] - dub, bxy[:, 1] - dvb))
        dxb = predb[:, 0][:, None] - axy[None, :, 0]
        dyb = predb[:, 1][:, None] - axy[None, :, 1]
        Db = dxb * dxb + dyb * dyb
        ii_back = np.argmin(Db, axis=1)
        min_b = np.sqrt(Db[np.arange(nb), ii_back])

        mutual = ii_back[jj] == np.arange(len(pa))
        valid = (min_a <= gate) & (min_b[jj] <= gate)
        take = valid & mutual
        if int(take.sum()) < 4 and it < 2:
            take = valid

        ii = np.where(take)[0]
        if len(ii) < 3:
            continue
        js = jj[ii]
        mid = 0.5 * (axy[ii] + bxy[js])
        disp = bxy[js] - axy[ii]

        wamp = np.sqrt(np.maximum(pa[ii, 2], 1e-12) *
                       np.maximum(pb[js, 2], 1e-12))
        wamp = wamp / (float(np.median(wamp)) + 1e-12)
        wamp = np.clip(wamp, 0.1, 4.0)
        rr = (mid[:, 0] - _C) ** 2 + (mid[:, 1] - _C) ** 2
        wspace = np.exp(-rr / (2.0 * 30.0 * 30.0))
        w = wamp * wspace

        full = len(ii) >= 14
        p = _fit(mid, disp, w, full)
        vals = _eval(p, mid)
        er = np.sqrt((disp[:, 0] - vals[0]) ** 2 +
                     (disp[:, 1] - vals[1]) ** 2)
        good = er < max(1.2, 3.0 * float(np.median(er)) + 0.25)
        if int(good.sum()) >= 5:
            w2 = w[good]
            p = _fit(mid[good], disp[good], w2,
                     int(good.sum()) >= 14)
        last_n = len(ii)

    return p, last_n


def _score(fa, fb, p):
    idx = np.arange(44, 84)
    Yg, Xg = np.meshgrid(idx.astype(float), idx.astype(float), indexing='ij')
    xy = np.column_stack((Xg.ravel(), Yg.ravel()))
    du, dv = _eval(p, xy)
    if abs(float(p[0, 0])) > 9.5 or abs(float(p[1, 0])) > 9.5:
        return -2.0
    xs = (Xg + du.reshape(Xg.shape)).ravel()
    ys = (Yg + dv.reshape(Yg.shape)).ravel()
    samp = nd.map_coordinates(fb, [ys, xs], order=1, mode='constant', cval=0.0)
    a = fa[44:84, 44:84].ravel()
    b = samp
    xx = Xg.ravel() - _C
    yy = Yg.ravel() - _C
    w = np.exp(-(xx * xx + yy * yy) / (2.0 * 15.0 * 15.0))
    sa = float((w * a * a).sum())
    sb = float((w * b * b).sum())
    if sa <= 1e-12 or sb <= 1e-12:
        return -1.0
    return float((w * a * b).sum() / (np.sqrt(sa * sb) + 1e-15))


def _forward(pa, pb, fa, fb):
    fb_trans = _translation(fa, fb)
    modes = _modes(pa, pb, fb_trans)
    best_p = None
    best_s = -1e9
    for d0 in modes:
        p, _ = _track(pa, pb, d0)
        s = _score(fa, fb, p)
        if s > best_s:
            best_s = s
            best_p = p

    if best_p is None:
        p = np.zeros((2, 6), dtype=float)
        p[0, 0], p[1, 0] = fb_trans
    else:
        p = best_p

    u0 = float(p[0, 0] + _Q10 * (p[0, 3] + p[0, 5]))
    v0 = float(p[1, 0] + _Q10 * (p[1, 3] + p[1, 5]))
    return float(np.clip(u0, -9.0, 9.0)), float(np.clip(v0, -9.0, 9.0))


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    pa, fa = _feature(A, G)
    pb, fb = _feature(B, G)

    uf, vf = _forward(pa, pb, fa, fb)
    ub, vb = _forward(pb, pa, fb, fa)

    u = 0.5 * (uf - ub)
    v = 0.5 * (vf - vb)
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))
