import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D = D - np.median(D)
    D = D - nd.gaussian_filter(D, 5.0, mode="reflect")
    D = D - np.median(D)
    s = 1.4826 * np.median(np.abs(D)) + 1e-6
    D = D / s
    return np.clip(D, -8.0, 8.0)


def _sub(l, m, r):
    d = l - 2.0 * m + r
    if d < -1e-10:
        return float(np.clip(0.5 * (l - r) / d, -0.55, 0.55))
    if l > 1e-9 and m > 1e-9 and r > 1e-9:
        dl = np.log(l) - 2.0 * np.log(m) + np.log(r)
        if dl < -1e-10:
            return float(np.clip(0.5 * (np.log(l) - np.log(r)) / dl,
                                 -0.55, 0.55))
    return 0.0


def _peak(C, R):
    cn = C.shape[0] // 2
    S = C[cn - R - 1:cn + R + 2, cn - R - 1:cn + R + 2]
    T = S[1:-1, 1:-1]
    jj, ii = np.unravel_index(np.argmax(T), T.shape)
    j, i = jj + 1, ii + 1
    c0 = float(S[j, i])
    if c0 <= 0.0:
        return None
    dx = _sub(float(S[j, i - 1]), c0, float(S[j, i + 1]))
    dy = _sub(float(S[j - 1, i]), c0, float(S[j + 1, i]))
    return (i - (R + 1) + dx, j - (R + 1) + dy)


def _corr_peak(a, b, w):
    fa = np.fft.fft2(a * w)
    fb = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)
    return _peak(C, 11)


def _global_init(A, B, sig):
    n = A.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * sig * sig))
    pf = _corr_peak(A, B, w)
    pr = _corr_peak(B, A, w)
    if pf is None or pr is None:
        return 0.0, 0.0
    u = 0.5 * (pf[0] - pr[0])
    v = 0.5 * (pf[1] - pr[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))


def _count_particles(P):
    mx = nd.maximum_filter(P, size=3)
    return int(np.sum((P == mx) & (P > 3.8)))


def _solve_affine(A, B, p, xs, ys, wbase):
    n = A.shape[0]
    c = (n - 1) / 2.0
    xn = (xs - c) / 10.0
    yn = (ys - c) / 10.0
    p = np.asarray(p, float).copy()

    for blur, iters in ((2.0, 4), (0.8, 4)):
        aa = nd.gaussian_filter(A, blur, mode="reflect") if blur > 0.0 else A
        bb = nd.gaussian_filter(B, blur, mode="reflect") if blur > 0.0 else B
        ac = nd.spline_filter(aa, order=3, mode="mirror")
        bc = nd.spline_filter(bb, order=3, mode="mirror")
        ay, ax = np.gradient(aa)
        by, bx = np.gradient(bb)

        for _ in range(iters):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            xa = xs - 0.5 * U
            ya = ys - 0.5 * V
            xb = xs + 0.5 * U
            yb = ys + 0.5 * V

            valid = ((xa > 1.5) & (xa < n - 2.5) &
                     (xb > 1.5) & (xb < n - 2.5) &
                     (ya > 1.5) & (ya < n - 2.5) &
                     (yb > 1.5) & (yb < n - 2.5)).astype(float)

            Aw = nd.map_coordinates(ac, [ya, xa], order=3,
                                    prefilter=False, mode="mirror")
            Bw = nd.map_coordinates(bc, [yb, xb], order=3,
                                    prefilter=False, mode="mirror")
            gxa = nd.map_coordinates(ax, [ya, xa], order=1, mode="nearest")
            gya = nd.map_coordinates(ay, [ya, xa], order=1, mode="nearest")
            gxb = nd.map_coordinates(bx, [yb, xb], order=1, mode="nearest")
            gyb = nd.map_coordinates(by, [yb, xb], order=1, mode="nearest")

            gx = 0.5 * (gxa + gxb)
            gy = 0.5 * (gya + gyb)
            r = Bw - Aw

            wv = wbase * valid
            sw = float(np.sum(wv)) + 1e-12
            if sw < 1e-8:
                break
            sc = np.sqrt(float(np.sum(wv * r * r)) / sw)
            cc = max(2.5 * sc, 1.0)
            w = wv / (1.0 + (r / cc) ** 2)

            J = np.stack([
                gx, gx * xn, gx * yn,
                gy, gy * xn, gy * yn
            ], axis=1)
            H = J.T @ (J * w[:, None])
            rhs = -(J.T @ (w * r))
            tr = float(np.trace(H)) / 6.0 + 1e-12
            regv = tr * np.array([1e-4, 1e-2, 1e-2,
                                  1e-4, 1e-2, 1e-2])
            regv += np.array([1e-8, 1e-7, 1e-7, 1e-8, 1e-7, 1e-7])
            try:
                dp = np.linalg.solve(H + np.diag(regv), rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -0.8, 0.8)
            dp[3] = np.clip(dp[3], -0.8, 0.8)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.55, 0.55)
            p = p + dp
            p[0] = np.clip(p[0], -11.0, 11.0)
            p[3] = np.clip(p[3], -11.0, 11.0)
            p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -5.0, 5.0)
            if np.max(np.abs(dp)) < 1e-3:
                break
    return p


_GCN = np.array([-24.0, -8.0, 8.0, 24.0], float)


def _basis(dx, dy):
    tx = np.clip((np.asarray(dx) + 24.0) / 16.0, 0.0, 3.0)
    ty = np.clip((np.asarray(dy) + 24.0) / 16.0, 0.0, 3.0)
    ix = np.floor(tx).astype(int)
    iy = np.floor(ty).astype(int)
    fx = tx - ix
    fy = ty - iy
    ix1 = np.minimum(ix + 1, 3)
    iy1 = np.minimum(iy + 1, 3)
    m = len(tx)
    B = np.zeros((m, 16), float)
    row = np.arange(m)
    np.add.at(B, (row, iy * 4 + ix), (1.0 - fy) * (1.0 - fx))
    np.add.at(B, (row, iy * 4 + ix1), (1.0 - fy) * fx)
    np.add.at(B, (row, iy1 * 4 + ix), fy * (1.0 - fx))
    np.add.at(B, (row, iy1 * 4 + ix1), fy * fx)
    return B


def _make_reg():
    R = np.zeros((16, 16), float)

    def add(entries, amp=1.0):
        v = np.zeros(16, float)
        for idx, val in entries:
            v[idx] += val
        R[:] += amp * np.outer(v, v)

    for iy in range(4):
        for ix in range(2):
            add(((iy * 4 + ix, 1.0),
                 (iy * 4 + ix + 1, -2.0),
                 (iy * 4 + ix + 2, 1.0)))
    for iy in range(2):
        for ix in range(4):
            add(((iy * 4 + ix, 1.0),
                 ((iy + 1) * 4 + ix, -2.0),
                 ((iy + 2) * 4 + ix, 1.0)))
    for iy in range(3):
        for ix in range(3):
            add(((iy * 4 + ix, 0.5),
                 ((iy + 1) * 4 + ix, -0.5),
                 (iy * 4 + ix + 1, -0.5),
                 ((iy + 1) * 4 + ix + 1, 0.5)))
    return R


_REG = _make_reg()


def _solve_grid(A, B, p, xs, ys, wbase, Bmat):
    n = A.shape[0]
    ac = nd.spline_filter(A, order=3, mode="mirror")
    bc = nd.spline_filter(B, order=3, mode="mirror")
    ay, ax = np.gradient(A)
    by, bx = np.gradient(B)

    xg, yg = np.meshgrid(_GCN, _GCN)
    dxc = xg.ravel()
    dyc = yg.ravel()
    cu = p[0] + p[1] * dxc / 10.0 + p[2] * dyc / 10.0
    cv = p[3] + p[4] * dxc / 10.0 + p[5] * dyc / 10.0

    for _ in range(3):
        U = Bmat @ cu
        V = Bmat @ cv
        xa = xs - 0.5 * U
        ya = ys - 0.5 * V
        xb = xs + 0.5 * U
        yb = ys + 0.5 * V

        valid = ((xa > 1.5) & (xa < n - 2.5) &
                 (xb > 1.5) & (xb < n - 2.5) &
                 (ya > 1.5) & (ya < n - 2.5) &
                 (yb > 1.5) & (yb < n - 2.5)).astype(float)

        Aw = nd.map_coordinates(ac, [ya, xa], order=3,
                                prefilter=False, mode="mirror")
        Bw = nd.map_coordinates(bc, [yb, xb], order=3,
                                prefilter=False, mode="mirror")
        gxa = nd.map_coordinates(ax, [ya, xa], order=1, mode="nearest")
        gya = nd.map_coordinates(ay, [ya, xa], order=1, mode="nearest")
        gxb = nd.map_coordinates(bx, [yb, xb], order=1, mode="nearest")
        gyb = nd.map_coordinates(by, [yb, xb], order=1, mode="nearest")

        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)
        r = Bw - Aw

        wv = wbase * valid
        sw = float(np.sum(wv)) + 1e-12
        if sw < 1e-8:
            break
        sc = np.sqrt(float(np.sum(wv * r * r)) / sw)
        cc = max(2.5 * sc, 1.0)
        w = wv / (1.0 + (r / cc) ** 2)

        Huu = Bmat.T @ (Bmat * (w * gx * gx)[:, None])
        Huv = Bmat.T @ (Bmat * (w * gx * gy)[:, None])
        Hvv = Bmat.T @ (Bmat * (w * gy * gy)[:, None])
        ru = -(Bmat.T @ (w * gx * r))
        rv = -(Bmat.T @ (w * gy * r))

        H = np.zeros((32, 32), float)
        H[:16, :16] = Huu
        H[:16, 16:] = Huv
        H[16:, :16] = Huv.T
        H[16:, 16:] = Hvv

        scale = (float(np.trace(Huu)) + float(np.trace(Hvv))) / 32.0 + 1e-9
        lam = 0.06 * scale
        diag = 5e-4 * scale + 1e-8
        RB = lam * _REG + diag * np.eye(16)
        H[:16, :16] += RB
        H[16:, 16:] += RB
        rhs = np.concatenate([ru, rv])

        try:
            dp = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break
        du = np.clip(dp[:16], -0.8, 0.8)
        dv = np.clip(dp[16:], -0.8, 0.8)
        cu += du
        cv += dv
        if max(np.max(np.abs(du)), np.max(np.abs(dv))) < 2e-3:
            break
    return cu, cv


def _eval_grid(cu, cv, x, y, c):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    B = _basis(x - c, y - c)
    return B @ cu, B @ cv


def _detect(P, c):
    D = (nd.gaussian_filter(P, 0.8, mode="reflect") -
         nd.gaussian_filter(P, 2.1, mode="reflect"))
    md = np.median(D)
    sD = 1.4826 * np.median(np.abs(D - md)) + 1e-6
    thr = max(0.55, 3.0 * sD)
    mx = nd.maximum_filter(D, size=3, mode="nearest")
    jj, ii = np.nonzero((D == mx) & (D > thr))
    if len(ii) == 0:
        return np.zeros((0, 3), float)
    rr = (ii - c) ** 2 + (jj - c) ** 2
    keep = rr < 39.0 ** 2
    ii = ii[keep]
    jj = jj[keep]
    if len(ii) == 0:
        return np.zeros((0, 3), float)
    vals = D[jj, ii]
    order = np.argsort(vals)[::-1][:360]
    jj = jj[order]
    ii = ii[order]
    vals = vals[order]

    out = []
    n = P.shape[0]
    gy, gx = np.mgrid[-2:3, -2:3].astype(float)
    for j, i, amp in zip(jj, ii, vals):
        if j < 2 or j >= n - 2 or i < 2 or i >= n - 2:
            continue
        patch = D[j - 2:j + 3, i - 2:i + 3]
        ww = np.clip(patch - 0.18 * float(amp), 0.0, None)
        sw = float(ww.sum())
        if sw <= 1e-9:
            continue
        dx = float((ww * gx).sum() / sw)
        dy = float((ww * gy).sum() / sw)
        dx = float(np.clip(dx, -0.75, 0.75))
        dy = float(np.clip(dy, -0.75, 0.75))
        out.append((i + dx, j + dy, float(amp)))
    if not out:
        return np.zeros((0, 3), float)
    return np.asarray(out, float)


def _match_dir(P1, P2, cu, cv, sign, c, gate):
    if len(P1) < 4 or len(P2) < 4:
        return None
    x1 = P1[:, 0]
    y1 = P1[:, 1]
    u0, v0 = _eval_grid(cu, cv, x1, y1, c)
    xm0 = x1 + 0.5 * sign * u0
    ym0 = y1 + 0.5 * sign * v0
    u1, v1 = _eval_grid(cu, cv, xm0, ym0, c)
    tx = x1 + sign * u1
    ty = y1 + sign * v1

    dx = tx[:, None] - P2[:, 0][None, :]
    dy = ty[:, None] - P2[:, 1][None, :]
    D2 = dx * dx + dy * dy
    jbest = np.argmin(D2, axis=1)
    ibest = np.argmin(D2, axis=0)
    rows = np.arange(len(P1))
    dmin = D2[rows, jbest]
    mutual = (ibest[jbest] == rows) & (dmin < gate * gate)
    ia = rows[mutual]
    if len(ia) < 4:
        return None
    jb = jbest[mutual]

    x2 = P2[jb, 0]
    y2 = P2[jb, 1]
    xm = 0.5 * (x1[ia] + x2)
    ym = 0.5 * (y1[ia] + y2)
    up, vp = _eval_grid(cu, cv, xm, ym, c)
    ru = (x2 - x1[ia]) - sign * up
    rv = (y2 - y1[ia]) - sign * vp

    good = np.hypot(ru, rv) < max(1.8, 2.2 * gate)
    if np.sum(good) < 4:
        return None
    amp = 0.5 * (P1[ia[good], 2] + P2[jb[good], 2])
    wamp = np.sqrt(np.clip(amp, 0.3, 8.0))
    return xm[good], ym[good], ru[good], rv[good], wamp


def _fit_correction(xm, ym, ru, rv, wamp, h, c):
    N = len(xm)
    if N < 5:
        return 0.0, 0.0, 0.0
    dx = xm - c
    dy = ym - c
    zx = dx / h
    zy = dy / h
    Bm = np.stack([np.ones_like(zx), zx, zy,
                   0.5 * zx * zx, zx * zy, 0.5 * zy * zy], axis=1)
    r2 = dx * dx + dy * dy
    w0 = np.exp(-r2 / (2.0 * h * h)) * wamp
    if float(w0.sum()) < 1e-8:
        return 0.0, 0.0, 0.0

    w = w0.copy()
    coef = None
    med = 1.0
    for _ in range(6):
        sw = float(w.sum()) + 1e-12
        H = Bm.T @ (Bm * w[:, None])
        reg = sw * np.array([0.0, 0.015, 0.015, 0.12, 0.12, 0.12])
        reg = reg + np.array([1e-8, 1e-7, 1e-7, 1e-6, 1e-6, 1e-6])
        try:
            coef = np.linalg.solve(
                H + np.diag(reg),
                Bm.T @ (w[:, None] * np.stack([ru, rv], axis=1)))
        except np.linalg.LinAlgError:
            return 0.0, 0.0, 0.0
        if not np.all(np.isfinite(coef)):
            return 0.0, 0.0, 0.0
        pred = Bm @ coef
        rad = np.hypot(ru - pred[:, 0], rv - pred[:, 1])
        med = float(np.median(rad))
        cc = max(0.12, 1.8 * med)
        w = w0 / (1.0 + (rad / cc) ** 2)

    off = np.arange(-4.5, 5.0, 1.0)
    ox, oy = np.meshgrid(off, off)
    zx = ox.ravel() / h
    zy = oy.ravel() / h
    Bc = np.stack([np.ones_like(zx), zx, zy,
                   0.5 * zx * zx, zx * zy, 0.5 * zy * zy], axis=1)
    meanB = Bc.mean(axis=0)
    corr = meanB @ coef

    conf = (N / (N + 6.0)) / (1.0 + (med / 0.50) ** 2)
    conf = float(np.clip(conf, 0.0, 1.0))
    return float(corr[0]), float(corr[1]), conf


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)
    n = PA.shape[0]
    c = (n - 1) / 2.0

    cnt = 0.5 * (_count_particles(PA) + _count_particles(PB))
    dens = 100.0 * cnt / float(PA.size)

    sig_w = float(np.clip(8.0 * np.sqrt(3.0 / max(dens, 0.6)),
                          5.8, 11.5))
    sig_grid = float(np.clip(1.15 * sig_w, 6.5, 13.0))
    sig_corr = float(np.clip(1.5 * sig_w, 11.0, 19.0))

    u0, v0 = _global_init(PA, PB, sig_corr)
    p0 = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    Y, X = np.mgrid[:n, :n].astype(float)
    dx = X - c
    dy = Y - c
    r2 = dx * dx + dy * dy
    Rsel = 3.05 * max(sig_w, sig_grid)
    sel = r2 <= Rsel * Rsel
    xs = X[sel]
    ys = Y[sel]
    r2s = r2[sel]

    w_aff = np.exp(-r2s / (2.0 * sig_w * sig_w))
    p = _solve_affine(PA, PB, p0, xs, ys, w_aff)

    w_grid = np.exp(-r2s / (2.0 * sig_grid * sig_grid))
    Bmat = _basis(xs - c, ys - c)
    cu, cv = _solve_grid(PA, PB, p, xs, ys, w_grid, Bmat)

    off = np.arange(-4.5, 5.0, 1.0)
    ox, oy = np.meshgrid(off, off)
    Bc = _basis(ox.ravel(), oy.ravel()).mean(axis=0)
    ub = float(Bc @ cu)
    vb = float(Bc @ cv)

    # Subpixel particle-verified correction to the dense symmetric field.
    corr_u = 0.0
    corr_v = 0.0
    if dens < 6.5:
        spacing = np.sqrt(100.0 / max(dens, 0.35))
        gate = float(np.clip(0.32 * spacing, 0.85, 2.3))
        h = float(np.clip(2.2 * spacing, 14.0, 28.0))
        dA = _detect(PA, c)
        dB = _detect(PB, c)
        if len(dA) >= 6 and len(dB) >= 6:
            mf = _match_dir(dA, dB, cu, cv, +1.0, c, gate)
            mr = _match_dir(dB, dA, cu, cv, -1.0, c, gate)
            if mf is not None:
                cf = _fit_correction(*mf, h, c)
            else:
                cf = (0.0, 0.0, 0.0)
            if mr is not None:
                cr = _fit_correction(*mr, h, c)
            else:
                cr = (0.0, 0.0, 0.0)

            wf = cf[2]
            wr = cr[2]
            ws = wf + wr
            if ws > 1e-6:
                scale = min(1.0, ws)
                corr_u = scale * (wf * cf[0] - wr * cr[0]) / ws
                corr_v = scale * (wf * cf[1] - wr * cr[1]) / ws
                corr_u = float(np.clip(corr_u, -1.0, 1.0))
                corr_v = float(np.clip(corr_v, -1.0, 1.0))

    u = ub + corr_u
    v = vb + corr_v

    if (not np.isfinite(u)) or (not np.isfinite(v)) or \
            abs(u) > 11.0 or abs(v) > 11.0:
        return float(np.clip(p[0], -10.5, 10.5)), \
               float(np.clip(p[3], -10.5, 10.5))
    return float(np.clip(u, -10.5, 10.5)), \
           float(np.clip(v, -10.5, 10.5))
