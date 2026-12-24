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


def _peak_shift(C, R):
    n = C.shape[0]
    cn = n // 2
    S = C[cn - R:cn + R + 1, cn - R:cn + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j = jj + cn - R
    i = ii + cn - R
    c0 = float(C[j, i])
    dx = _sub(float(C[j, i - 1]), c0, float(C[j, i + 1]))
    dy = _sub(float(C[j - 1, i]), c0, float(C[j + 1, i]))
    med = float(np.median(C))
    mad = 1.4826 * float(np.median(np.abs(C - med))) + 1e-9
    z = (c0 - med) / mad
    return float(i - cn + dx), float(j - cn + dy), c0, z


def _global_init(A, B, sig):
    n = A.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * sig * sig))
    a = (A - A.mean()) * w
    b = (B - B.mean()) * w
    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)
    C1 = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)
    C2 = np.fft.fftshift(np.fft.ifft2(np.conj(fb) * fa).real)
    p1 = _peak_shift(C1, 12)
    p2 = _peak_shift(C2, 12)
    u = 0.5 * (p1[0] - p2[0])
    v = 0.5 * (p1[1] - p2[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))


def _count_particles(P):
    mx = nd.maximum_filter(P, size=3)
    return int(np.sum((P == mx) & (P > 3.8)))


_L = 7
_NN = _L * _L
_GN = np.linspace(-30.0, 30.0, _L)


def _basis(dx, dy):
    dx = np.asarray(dx, float)
    dy = np.asarray(dy, float)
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


def _make_bending():
    rows = []

    def add(entries, amp=1.0):
        v = np.zeros(_NN, float)
        for idx, val in entries:
            v[idx] += amp * val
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
    S = np.asarray(rows, float)
    return S.T @ S


_CURV = _make_bending()


def _patch_residual(Aw, Bw, cx, cy, N, R):
    h = N // 2
    y0, y1 = cy - h, cy + h + 1
    x0, x1 = cx - h, cx + h + 1
    if y0 < 0 or x0 < 0 or y1 > Aw.shape[0] or x1 > Aw.shape[1]:
        return 0.0, 0.0, 0.0
    pa = Aw[y0:y1, x0:x1]
    pb = Bw[y0:y1, x0:x1]
    win = np.outer(np.hanning(N), np.hanning(N))
    a = (pa - pa.mean()) * win
    b = (pb - pb.mean()) * win
    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)
    C1 = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)
    C2 = np.fft.fftshift(np.fft.ifft2(np.conj(fb) * fa).real)
    p1 = _peak_shift(C1, R)
    p2 = _peak_shift(C2, R)
    du = 0.5 * (p1[0] - p2[0])
    dv = 0.5 * (p1[1] - p2[1])
    z = 0.5 * (p1[3] + p2[3])
    return du, dv, z


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)
    n = PA.shape[0]
    c = (n - 1) / 2.0

    cnt = 0.5 * (_count_particles(PA) + _count_particles(PB))
    dens = 100.0 * cnt / float(PA.size)

    sig_corr = float(np.clip(9.0 * np.sqrt(3.0 / max(dens, 0.6)),
                             12.0, 20.0))
    u0, v0 = _global_init(PA, PB, sig_corr)

    Y, X = np.mgrid[:n, :n].astype(float)
    Bfull = _basis(X - 64.0, Y - 64.0)

    n_adapt = int(round(np.sqrt(1100.0 / max(dens, 0.35))))
    if n_adapt % 2 == 0:
        n_adapt += 1
    n_adapt = int(np.clip(n_adapt, 17, 35))
    n2 = int(np.clip(max(25, n_adapt), 25, 37))
    if n2 % 2 == 0:
        n2 += 1

    passes = ((41, 11), (n2, 8), (n_adapt, 5))
    ac = nd.spline_filter(PA, order=3, mode="mirror")
    bc = nd.spline_filter(PB, order=3, mode="mirror")

    cu = np.full(_NN, u0, float)
    cv = np.full(_NN, v0, float)

    xg, yg = np.meshgrid(_GN, _GN)
    nodes_dx = xg.ravel()
    nodes_dy = yg.ravel()
    node_ix = (64.0 + nodes_dx).astype(int)
    node_iy = (64.0 + nodes_dy).astype(int)
    spatial_w = np.exp(-(nodes_dx ** 2 + nodes_dy ** 2) /
                       (2.0 * 27.0 * 27.0))

    lam = float(np.clip(0.10 + 0.28 / max(dens, 0.4), 0.10, 0.72))
    Hreg = lam * _CURV

    for Npatch, R in passes:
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

        w = np.zeros(_NN, float)
        mu = np.zeros(_NN, float)
        mv = np.zeros(_NN, float)
        Rloc = min(R, Npatch // 2 - 3)
        for k in range(_NN):
            du, dv, z = _patch_residual(
                Aw, Bw, node_ix[k], node_iy[k], Npatch, Rloc)
            snr_w = 0.03 + np.clip((z - 2.0) / 10.0, 0.0, 1.2)
            w[k] = spatial_w[k] * snr_w
            mu[k] = cu[k] + du
            mv[k] = cv[k] + dv

        H = Hreg + np.diag(w) + 1e-6 * np.eye(_NN)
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
    Bc = _basis(63.5 + ox.ravel() - 64.0,
                63.5 + oy.ravel() - 64.0).mean(axis=0)
    u = float(Bc @ cu)
    v = float(Bc @ cv)

    if (not np.isfinite(u)) or (not np.isfinite(v)) or \
            abs(u) > 11.0 or abs(v) > 11.0:
        return float(np.clip(u0, -10.5, 10.5)), \
               float(np.clip(v0, -10.5, 10.5))
    return float(np.clip(u, -10.5, 10.5)), \
           float(np.clip(v, -10.5, 10.5))
