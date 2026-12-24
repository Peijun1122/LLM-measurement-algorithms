import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= np.median(D)
    D -= nd.gaussian_filter(D, 5.0, mode="reflect")
    D -= np.median(D)
    s = 1.4826 * np.median(np.abs(D)) + 1e-6
    D /= s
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
    n = C.shape[0]
    cn = n // 2
    R = min(R, cn - 1)
    S = C[cn - R:cn + R + 1, cn - R:cn + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j = jj + cn - R
    i = ii + cn - R
    c0 = float(C[j, i])
    if c0 <= 0.0:
        return None
    dx = _sub(float(C[j, i - 1]), c0, float(C[j, i + 1]))
    dy = _sub(float(C[j - 1, i]), c0, float(C[j + 1, i]))
    med = float(np.median(C))
    mad = 1.4826 * float(np.median(np.abs(C - med))) + 1e-9
    z = (c0 - med) / mad
    rad = float(np.hypot(i - cn, j - cn))
    return float(i - cn + dx), float(j - cn + dy), c0, z, rad


def _corr_peak(a, b, w, R):
    fa = np.fft.rfft2(a * w)
    fb = np.fft.rfft2(b)
    C = np.fft.fftshift(np.fft.irfft2(np.conj(fa) * fb, s=a.shape))
    return _peak(C, R)


def _global_init(A, B, sig):
    n = A.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * sig * sig))
    p1 = _corr_peak(A, B, w, 12)
    p2 = _corr_peak(B, A, w, 12)
    if p1 is None or p2 is None:
        return 0.0, 0.0
    u = 0.5 * (p1[0] - p2[0])
    v = 0.5 * (p1[1] - p2[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))


def _count_particles(P):
    mx = nd.maximum_filter(P, size=3, mode="nearest")
    return int(np.sum((P == mx) & (P > 3.8)))


_L = 7
_NN = _L * _L
_GN = np.linspace(-30.0, 30.0, _L)


def _basis(dx, dy):
    dx = np.asarray(dx, float).ravel()
    dy = np.asarray(dy, float).ravel()
    tx = np.clip((dx + 30.0) / 10.0, 0.0, 6.0)
    ty = np.clip((dy + 30.0) / 10.0, 0.0, 6.0)
    ix = np.floor(tx).astype(int)
    iy = np.floor(ty).astype(int)
    fx = tx - ix
    fy = ty - iy
    ix1 = np.minimum(ix + 1, 6)
    iy1 = np.minimum(iy + 1, 6)
    m = len(tx)
    Bm = np.zeros((m, _NN), float)
    row = np.arange(m)
    np.add.at(Bm, (row, iy * _L + ix), (1.0 - fy) * (1.0 - fx))
    np.add.at(Bm, (row, iy * _L + ix1), (1.0 - fy) * fx)
    np.add.at(Bm, (row, iy1 * _L + ix), fy * (1.0 - fx))
    np.add.at(Bm, (row, iy1 * _L + ix1), fy * fx)
    return Bm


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


def _patch_residuals(Aw, Bw, node_ix, node_iy, N, R):
    K = len(node_ix)
    h = N // 2
    offs = np.arange(-h, h + 1)
    yy = node_iy[:, None, None] + offs[None, :, None]
    xx = node_ix[:, None, None] + offs[None, None, :]
    pa = Aw[yy, xx]
    pb = Bw[yy, xx]

    win = np.outer(np.hanning(N), np.hanning(N))[None, :, :]
    a = (pa - pa.mean(axis=(1, 2), keepdims=True)) * win
    b = (pb - pb.mean(axis=(1, 2), keepdims=True)) * win
    ea = np.sum(a * a, axis=(1, 2)) + 1e-12
    eb = np.sum(b * b, axis=(1, 2)) + 1e-12

    fa = np.fft.rfft2(a, axes=(-2, -1))
    fb = np.fft.rfft2(b, axes=(-2, -1))
    C = np.fft.fftshift(
        np.fft.irfft2(np.conj(fa) * fb, s=(N, N), axes=(-2, -1)),
        axes=(-2, -1)
    )

    du = np.zeros(K, float)
    dv = np.zeros(K, float)
    wgt = np.zeros(K, float)

    for k in range(K):
        pk = _peak(C[k], R)
        if pk is None:
            continue
        dx, dy, c0, z, rad = pk
        corr = c0 * float(N * N) / np.sqrt(float(ea[k] * eb[k]))
        qz = float(np.clip((z - 2.2) / 7.0, 0.0, 1.0))
        qc = float(np.clip((corr - 0.05) / 0.22, 0.0, 1.0))
        edge = 1.0 if rad < R - 0.9 else 0.25
        q = edge * min(1.15, (0.5 * qz + 0.5 * qc) * (0.3 + 0.7 * qc))
        du[k] = dx
        dv[k] = dy
        wgt[k] = q
    return du, dv, wgt


def _solve_patches(PA, PB, cu, cv, Bfull, node_ix, node_iy,
                   spatial_w, passes, lam0, delta):
    n = PA.shape[0]
    ac = nd.spline_filter(PA, order=3, mode="mirror")
    bc = nd.spline_filter(PB, order=3, mode="mirror")
    Y, X = np.mgrid[:n, :n].astype(float)

    for N, R, mult in passes:
        U = (Bfull @ cu).reshape(n, n)
        V = (Bfull @ cv).reshape(n, n)
        xa = X - 0.5 * U
        ya = Y - 0.5 * V
        xb = X + 0.5 * U
        yb = Y + 0.5 * V
        Aw = nd.map_coordinates(ac, [ya, xa], order=3,
                                prefilter=False, mode="mirror")
        Bw = nd.map_coordinates(bc, [yb, xb], order=3,
                                prefilter=False, mode="mirror")

        du, dv, q = _patch_residuals(Aw, Bw, node_ix, node_iy, N, R)
        w = spatial_w * (0.015 + q)
        mu = cu + du
        mv = cv + dv

        rr_u = _ST @ cu
        rr_v = _ST @ cv
        mag = np.sqrt(rr_u * rr_u + rr_v * rr_v)
        cw = 1.0 / np.sqrt(1.0 + (mag / delta) ** 2)
        Lreg = _ST.T @ (_ST * cw[:, None])
        lam = lam0 * mult

        H = lam * Lreg + np.diag(w + 1e-8)
        rhs = np.stack([w * mu, w * mv], axis=1)
        try:
            sol = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if np.all(np.isfinite(sol)):
            cu = np.clip(sol[:, 0], -10.5, 10.5)
            cv = np.clip(sol[:, 1], -10.5, 10.5)
    return cu, cv


def _solve_gradient(PA, PB, cu, cv, xs, ys, wbase, Bmat, delta):
    n = PA.shape[0]
    cu = np.asarray(cu, float).copy()
    cv = np.asarray(cv, float).copy()

    for blur, iters in ((0.75, 2), (0.0, 4)):
        aa = nd.gaussian_filter(PA, blur, mode="reflect") if blur > 0 else PA
        bb = nd.gaussian_filter(PB, blur, mode="reflect") if blur > 0 else PB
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
            lam = 0.040 * scale

            rr_u = _ST @ cu
            rr_v = _ST @ cv
            mag = np.sqrt(rr_u * rr_u + rr_v * rr_v)
            cw = 1.0 / np.sqrt(1.0 + (mag / delta) ** 2)
            Lreg = _ST.T @ (_ST * cw[:, None])

            H = np.zeros((2 * _NN, 2 * _NN), float)
            RB = lam * Lreg + (1e-5 * scale) * np.eye(_NN)
            H[:_NN, :_NN] = Huu + RB
            H[:_NN, _NN:] = Huv
            H[_NN:, :_NN] = Huv.T
            H[_NN:, _NN:] = Hvv + RB

            ru_tot = rhs_u - lam * (Lreg @ cu)
            rv_tot = rhs_v - lam * (Lreg @ cv)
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
    cg = 64.0
    cout = 63.5

    cnt = 0.5 * (_count_particles(PA) + _count_particles(PB))
    dens = 100.0 * cnt / float(PA.size)

    sig_corr = float(np.clip(9.0 * np.sqrt(3.0 / max(dens, 0.6)),
                             12.0, 20.0))
    u0, v0 = _global_init(PA, PB, sig_corr)

    Y, X = np.mgrid[:n, :n].astype(float)
    Bfull = _basis(X - cg, Y - cg)

    n_adapt = int(round(np.sqrt(1100.0 / max(dens, 0.35))))
    if n_adapt % 2 == 0:
        n_adapt += 1
    n_adapt = int(np.clip(n_adapt, 17, 33))
    n2 = int(np.clip(max(25, n_adapt), 25, 35))
    if n2 % 2 == 0:
        n2 += 1

    passes = ((41, 10, 1.35), (n2, 8, 1.00), (n_adapt, 5, 0.70))

    xg, yg = np.meshgrid(_GN, _GN)
    nodes_dx = xg.ravel()
    nodes_dy = yg.ravel()
    node_ix = np.rint(cg + nodes_dx).astype(int)
    node_iy = np.rint(cg + nodes_dy).astype(int)
    spatial_w = np.exp(-(nodes_dx ** 2 + nodes_dy ** 2) /
                       (2.0 * 27.0 * 27.0))

    lam0 = float(np.clip(0.025 + 0.070 / max(dens, 0.4), 0.030, 0.110))
    delta = 0.40

    cu = np.full(_NN, u0, float)
    cv = np.full(_NN, v0, float)
    cu, cv = _solve_patches(PA, PB, cu, cv, Bfull,
                            node_ix, node_iy, spatial_w,
                            passes, lam0, delta)

    sig_grid = float(np.clip(
        1.2 * np.clip(8.0 * np.sqrt(3.0 / max(dens, 0.6)), 5.8, 11.5),
        8.0, 15.0))
    Rsel = float(np.clip(2.6 * sig_grid, 30.0, 34.0))
    dxp = X - cout
    dyp = Y - cout
    sel = (dxp * dxp + dyp * dyp) <= Rsel * Rsel
    xs = X[sel]
    ys = Y[sel]
    r2s = (xs - cout) ** 2 + (ys - cout) ** 2
    wbase = np.exp(-r2s / (2.0 * sig_grid * sig_grid))
    Bmat = _basis(xs - cg, ys - cg)

    cu, cv = _solve_gradient(PA, PB, cu, cv, xs, ys,
                             wbase, Bmat, delta)

    off = np.arange(-4.5, 5.0, 1.0)
    ox, oy = np.meshgrid(off, off)
    Bc = _basis(cout + ox.ravel() - cg,
                cout + oy.ravel() - cg).mean(axis=0)
    u = float(Bc @ cu)
    v = float(Bc @ cv)

    if (not np.isfinite(u)) or (not np.isfinite(v)) or \
            abs(u) > 11.0 or abs(v) > 11.0:
        return float(np.clip(u0, -10.5, 10.5)), \
               float(np.clip(v0, -10.5, 10.5))
    return float(np.clip(u, -10.5, 10.5)), \
           float(np.clip(v, -10.5, 10.5))
