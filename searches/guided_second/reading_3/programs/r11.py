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

    for blur, iters in ((2.0, 3), (0.8, 4)):
        aa = nd.gaussian_filter(A, blur, mode="reflect") if blur > 0 else A
        bb = nd.gaussian_filter(B, blur, mode="reflect") if blur > 0 else B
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

            J = np.stack([gx, gx * xn, gx * yn,
                          gy, gy * xn, gy * yn], axis=1)
            H = J.T @ (J * w[:, None])
            rhs = -(J.T @ (w * r))
            tr = float(np.trace(H)) / 6.0 + 1e-12
            reg = tr * np.array([1e-4, 1e-2, 1e-2,
                                 1e-4, 1e-2, 1e-2])
            reg += np.array([1e-8, 1e-7, 1e-7, 1e-8, 1e-7, 1e-7])
            try:
                dp = np.linalg.solve(H + np.diag(reg), rhs)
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


_L = 6
_NN = _L * _L
_GN = np.array([-25.0, -15.0, -5.0, 5.0, 15.0, 25.0], float)


def _basis(dx, dy):
    dx = np.asarray(dx, float)
    dy = np.asarray(dy, float)
    tx = np.clip((dx + 25.0) / 10.0, 0.0, 5.0)
    ty = np.clip((dy + 25.0) / 10.0, 0.0, 5.0)
    ix = np.floor(tx).astype(int)
    iy = np.floor(ty).astype(int)
    fx = tx - ix
    fy = ty - iy
    ix1 = np.minimum(ix + 1, 5)
    iy1 = np.minimum(iy + 1, 5)
    m = len(tx)
    B = np.zeros((m, _NN), float)
    row = np.arange(m)
    np.add.at(B, (row, iy * _L + ix), (1.0 - fy) * (1.0 - fx))
    np.add.at(B, (row, iy * _L + ix1), (1.0 - fy) * fx)
    np.add.at(B, (row, iy1 * _L + ix), fy * (1.0 - fx))
    np.add.at(B, (row, iy1 * _L + ix1), fy * fx)
    return B


def _make_stencils():
    rows = []

    def add(entries):
        v = np.zeros(_NN, float)
        for idx, val in entries:
            v[idx] += val
        rows.append(v)

    for iy in range(_L):
        for ix in range(_L - 2):
            add(((iy * _L + ix, 1.0),
                 (iy * _L + ix + 1, -2.0),
                 (iy * _L + ix + 2, 1.0)))
    for iy in range(_L - 2):
        for ix in range(_L):
            add(((iy * _L + ix, 1.0),
                 ((iy + 1) * _L + ix, -2.0),
                 ((iy + 2) * _L + ix, 1.0)))
    for iy in range(_L - 1):
        for ix in range(_L - 1):
            add(((iy * _L + ix, 0.5),
                 ((iy + 1) * _L + ix, -0.5),
                 (iy * _L + ix + 1, -0.5),
                 ((iy + 1) * _L + ix + 1, 0.5)))
    return np.asarray(rows, float)


_ST = _make_stencils()


def _solve_grid(A, B, cu, cv, cpur, cpvr, xs, ys, wbase, Bmat):
    n = A.shape[0]
    cu = np.asarray(cu, float).copy()
    cv = np.asarray(cv, float).copy()
    delta = 0.45

    for blur, iters in ((1.6, 3), (0.6, 3), (0.0, 4)):
        aa = nd.gaussian_filter(A, blur, mode="reflect") if blur > 0 else A
        bb = nd.gaussian_filter(B, blur, mode="reflect") if blur > 0 else B
        ac = nd.spline_filter(aa, order=3, mode="mirror")
        bc = nd.spline_filter(bb, order=3, mode="mirror")
        ay, ax = np.gradient(aa)
        by, bx = np.gradient(bb)

        for _ in range(iters):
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
            rhs_u = -(Bmat.T @ (w * gx * r))
            rhs_v = -(Bmat.T @ (w * gy * r))

            scale = (float(np.trace(Huu)) + float(np.trace(Hvv))) / \
                    (2.0 * _NN) + 1e-9
            lam = 0.055 * scale

            rr_u = _ST @ cu
            rr_v = _ST @ cv
            mag = np.sqrt(rr_u * rr_u + rr_v * rr_v)
            cw = 1.0 / np.sqrt(1.0 + (mag / delta) ** 2)
            Lreg = _ST.T @ (_ST * cw[:, None])

            prior = 4e-4 * scale + 1e-8
            ru_tot = rhs_u - lam * (Lreg @ cu) - prior * (cu - cpur)
            rv_tot = rhs_v - lam * (Lreg @ cv) - prior * (cv - cpvr)

            H = np.zeros((2 * _NN, 2 * _NN), float)
            RB = lam * Lreg
            H[:_NN, :_NN] = Huu + RB + prior * np.eye(_NN)
            H[:_NN, _NN:] = Huv
            H[_NN:, :_NN] = Huv.T
            H[_NN:, _NN:] = Hvv + RB + prior * np.eye(_NN)
            rhs = np.concatenate([ru_tot, rv_tot])

            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            du = np.clip(dp[:_NN], -0.8, 0.8)
            dv = np.clip(dp[_NN:], -0.8, 0.8)
            cu = np.clip(cu + du, -10.5, 10.5)
            cv = np.clip(cv + dv, -10.5, 10.5)
            if max(np.max(np.abs(du)), np.max(np.abs(dv))) < 2e-3:
                break
    return cu, cv


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)
    n = PA.shape[0]
    c = (n - 1) / 2.0

    cnt = 0.5 * (_count_particles(PA) + _count_particles(PB))
    dens = 100.0 * cnt / float(PA.size)

    sig_w = float(np.clip(8.0 * np.sqrt(3.0 / max(dens, 0.6)),
                          5.8, 11.5))
    sig_grid = float(np.clip(1.2 * sig_w, 8.0, 15.0))
    sig_corr = float(np.clip(1.5 * sig_w, 11.0, 19.0))

    u0, v0 = _global_init(PA, PB, sig_corr)
    p0 = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    Y, X = np.mgrid[:n, :n].astype(float)
    dx = X - c
    dy = Y - c
    r2 = dx * dx + dy * dy
    Rsel = float(np.clip(2.6 * sig_grid, 30.0, 34.0))
    sel = r2 <= Rsel * Rsel
    xs = X[sel]
    ys = Y[sel]
    r2s = r2[sel]

    w_aff = np.exp(-r2s / (2.0 * sig_w * sig_w))
    p = _solve_affine(PA, PB, p0, xs, ys, w_aff)

    xg, yg = np.meshgrid(_GN, _GN)
    dxg = xg.ravel()
    dyg = yg.ravel()
    cpur = p[0] + p[1] * dxg / 10.0 + p[2] * dyg / 10.0
    cpvr = p[3] + p[4] * dxg / 10.0 + p[5] * dyg / 10.0

    w_grid = np.exp(-r2s / (2.0 * sig_grid * sig_grid))
    Bmat = _basis(xs - c, ys - c)
    cu, cv = _solve_grid(PA, PB, cpur.copy(), cpvr.copy(),
                         cpur, cpvr, xs, ys, w_grid, Bmat)

    off = np.arange(-4.5, 5.0, 1.0)
    ox, oy = np.meshgrid(off, off)
    Bc = _basis(ox.ravel(), oy.ravel()).mean(axis=0)
    u = float(Bc @ cu)
    v = float(Bc @ cv)

    if (not np.isfinite(u)) or (not np.isfinite(v)) or \
            abs(u) > 11.0 or abs(v) > 11.0:
        return float(np.clip(p[0], -10.5, 10.5)), \
               float(np.clip(p[3], -10.5, 10.5))
    return float(np.clip(u, -10.5, 10.5)), \
           float(np.clip(v, -10.5, 10.5))
