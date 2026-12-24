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


def _sub_vec(l, m, r):
    l = np.asarray(l, float)
    m = np.asarray(m, float)
    r = np.asarray(r, float)
    d = l - 2.0 * m + r
    out = np.zeros_like(m)

    pos = (l > 1e-12) & (m > 1e-12) & (r > 1e-12)
    ll = np.log(np.where(pos, l, 1.0))
    mm = np.log(np.where(pos, m, 1.0))
    rr = np.log(np.where(pos, r, 1.0))
    dl = ll - 2.0 * mm + rr
    gm = pos & (dl < -1e-10)
    if np.any(gm):
        out[gm] = 0.5 * (ll[gm] - rr[gm]) / dl[gm]

    pm = (~gm) & (d < -1e-10)
    if np.any(pm):
        out[pm] = 0.5 * (l[pm] - r[pm]) / d[pm]
    return np.clip(out, -0.55, 0.55)


def _peaks_batch(C, R):
    K, n, _ = C.shape
    cn = n // 2
    R = min(int(R), cn - 1)
    S = C[:, cn - R:cn + R + 1, cn - R:cn + R + 1]
    w = 2 * R + 1
    idx = np.argmax(S.reshape(K, -1), axis=1)
    jj = idx // w
    ii = idx % w
    j = jj + cn - R
    i = ii + cn - R
    rows = np.arange(K)

    c0 = C[rows, j, i]
    dx = _sub_vec(C[rows, j, i - 1], c0, C[rows, j, i + 1])
    dy = _sub_vec(C[rows, j - 1, i], c0, C[rows, j + 1, i])

    med = np.median(C, axis=(1, 2))
    dev = np.abs(C - med[:, None, None])
    mad = 1.4826 * np.median(dev, axis=(1, 2)) + 1e-9
    z = (c0 - med) / mad
    rad = np.hypot(i - cn, j - cn)

    du = (i - cn) + dx
    dv = (j - cn) + dy
    return du, dv, c0, z, rad


def _corr_peak(a, b, w, R):
    fa = np.fft.rfft2(a * w)
    fb = np.fft.rfft2(b)
    C = np.fft.fftshift(
        np.fft.irfft2(np.conj(fa) * fb, s=a.shape)
    )
    du, dv, c0, z, rad = _peaks_batch(C[None, :, :], R)
    if c0[0] <= 0.0:
        return None
    return float(du[0]), float(dv[0])


def _global_init(A, B, sig):
    n = A.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * sig * sig))
    p1 = _corr_peak(A, B, w, 13)
    p2 = _corr_peak(B, A, w, 13)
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

    du, dv, c0, z, rad = _peaks_batch(C, R)
    corr = c0 * float(N * N) / np.sqrt(ea * eb)

    qz = np.clip((z - 2.2) / 7.0, 0.0, 1.0)
    qc = np.clip((corr - 0.05) / 0.25, 0.0, 1.0)
    edge = np.where(rad < R - 0.9, 1.0, 0.25)
    q = edge * np.clip(0.15 * qz + 0.25 * qc * (0.4 + 0.6 * qz),
                       0.0, 1.1)
    valid = (c0 > 0.0) & np.isfinite(du) & np.isfinite(dv)
    q = np.where(valid, q, 0.0)
    du = np.where(valid, du, 0.0)
    dv = np.where(valid, dv, 0.0)
    return du, dv, q


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)
    n = PA.shape[0]
    cg = 64.0
    cout = 63.5

    cnt = 0.5 * (_count_particles(PA) + _count_particles(PB))
    dens = 100.0 * cnt / float(PA.size)

    sig_corr = float(np.clip(
        9.0 * np.sqrt(3.0 / max(dens, 0.6)), 12.0, 20.0
    ))
    u0, v0 = _global_init(PA, PB, sig_corr)

    Y, X = np.mgrid[:n, :n].astype(float)
    Bfull = _basis(X - cg, Y - cg)

    n_adapt = int(round(np.sqrt(1100.0 / max(dens, 0.35))))
    n_adapt = int(np.clip(n_adapt, 17, 35))
    if n_adapt % 2 == 0:
        n_adapt += 1
    n2 = int(np.clip(max(25, n_adapt), 25, 37))
    if n2 % 2 == 0:
        n2 += 1

    passes = ((41, 11, 1.40),
              (n2, 8, 1.00),
              (n_adapt, 5, 0.65))

    ac = nd.spline_filter(PA, order=3, mode="mirror")
    bc = nd.spline_filter(PB, order=3, mode="mirror")

    cu = np.full(_NN, u0, float)
    cv = np.full(_NN, v0, float)

    xg, yg = np.meshgrid(_GN, _GN)
    nodes_dx = xg.ravel()
    nodes_dy = yg.ravel()
    node_ix = np.rint(cg + nodes_dx).astype(int)
    node_iy = np.rint(cg + nodes_dy).astype(int)

    spatial_w = np.exp(-(nodes_dx ** 2 + nodes_dy ** 2) /
                       (2.0 * 27.0 * 27.0))

    lam0 = float(np.clip(0.030 + 0.075 / max(dens, 0.4),
                         0.035, 0.115))
    delta = 0.40

    for Npatch, R, mult in passes:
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

        Rloc = min(R, Npatch // 2 - 3)
        du, dv, q = _patch_residuals(
            Aw, Bw, node_ix, node_iy, Npatch, Rloc
        )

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
