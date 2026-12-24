import numpy as np
from scipy import ndimage as nd, fft as sfft


def _poly(c, x, y):
    return c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y


def _vertex(a, b, c):
    den = a - 2.0 * b + c
    if den >= -1e-12:
        return 0.0
    v = 0.5 * (a - c) / den
    if not np.isfinite(v):
        return 0.0
    return float(np.clip(v, -0.5, 0.5))


def _sub_offset(C, i, j):
    ny, nx = C.shape
    if i <= 0 or i >= ny - 1 or j <= 0 or j >= nx - 1:
        return 0.0, 0.0
    mn = C.min()
    rng = C.max() - mn
    D = C - mn + 1e-8 * max(rng, 1e-9) + 1e-12
    L = np.log(D)
    ox = _vertex(L[i, j - 1], L[i, j], L[i, j + 1])
    oy = _vertex(L[i - 1, j], L[i, j], L[i + 1, j])
    if not np.isfinite(ox) or not np.isfinite(oy):
        return 0.0, 0.0
    return ox, oy


def _local_residual(IA, IBw, cx, cy, W, m):
    n = IA.shape[0]
    N = W + 2 * m
    sy = int(round(cy - W / 2.0 + 0.5))
    sx = int(round(cx - W / 2.0 + 0.5))
    by = sy - m
    bx = sx - m
    if sy < 0 or sx < 0 or sy + W > n or sx + W > n:
        return 0.0, 0.0, 1e-8
    if by < 0 or bx < 0 or by + N > n or bx + N > n:
        return 0.0, 0.0, 1e-8

    Ap = IA[sy:sy + W, sx:sx + W].astype(float)
    A0 = Ap - Ap.mean()
    na = np.sqrt(np.sum(A0 * A0)) + 1e-12
    Breg = IBw[by:by + N, bx:bx + N].astype(float)

    S = sfft.next_fast_len(2 * W + 2 * m - 1)
    fa = np.zeros((S, S), dtype=float)
    fb = np.zeros((S, S), dtype=float)
    fa[:W, :W] = A0
    fb[:N, :N] = Breg
    corr = sfft.irfft2(
        np.conj(sfft.rfft2(fa)) * sfft.rfft2(fb), s=(S, S)
    )

    L = 2 * m + 1
    Craw = corr[:L, :L].copy()

    c1 = np.zeros((N + 1, N + 1), dtype=float)
    c2 = np.zeros((N + 1, N + 1), dtype=float)
    c1[1:, 1:] = Breg.cumsum(0).cumsum(1)
    B2 = Breg * Breg
    c2[1:, 1:] = B2.cumsum(0).cumsum(1)

    k = np.arange(L)
    rr = k[:, None]
    cc = k[None, :]
    s1 = c1[rr + W, cc + W] - c1[rr, cc + W] - c1[rr + W, cc] + c1[rr, cc]
    s2 = c2[rr + W, cc + W] - c2[rr, cc + W] - c2[rr + W, cc] + c2[rr, cc]
    var = s2 - s1 * s1 / float(W * W)
    var = np.maximum(var, 1e-10)

    C = Craw / (na * np.sqrt(var) + 1e-12)
    i, j = np.unravel_index(np.argmax(C), C.shape)
    pmax = float(C[i, j])
    med = float(np.median(C))
    sd = float(np.std(C)) + 1e-9
    prom = (pmax - med) / sd

    ox, oy = _sub_offset(C, i, j)
    qx = (j - m) + ox
    qy = (i - m) + oy

    boundary = (i == 0 or i == L - 1 or j == 0 or j == L - 1)
    pk = max(pmax - med, 0.0)
    conf = float(np.clip((prom - 0.8) / 3.0, 0.08, 1.0))
    wt = (max(pk, 0.015) ** 2) * conf
    if boundary:
        wt *= 0.30
    return float(qx), float(qy), float(max(wt, 1e-10))


def _fit_poly(ox, oy, du, dv, wt):
    x = np.asarray(ox, float) / 10.0
    y = np.asarray(oy, float) / 10.0
    D = np.column_stack([
        np.ones_like(x), x, y, x * x, x * y, y * y
    ])
    w0 = np.maximum(np.asarray(wt, float), 1e-10)
    w = w0.copy()
    cu = np.zeros(6, dtype=float)
    cv = np.zeros(6, dtype=float)

    for it in range(2):
        H = D.T @ (D * w[:, None])
        sw = max(1.0, float(np.sum(w)))
        reg = np.diag([1e-10, 1e-8, 1e-8, 1e-4, 1e-4, 1e-4]) * sw
        Hr = H + reg
        rhs_u = D.T @ (w * du)
        rhs_v = D.T @ (w * dv)
        try:
            cu = np.linalg.solve(Hr, rhs_u)
            cv = np.linalg.solve(Hr, rhs_v)
        except np.linalg.LinAlgError:
            cu = np.linalg.lstsq(Hr, rhs_u, rcond=None)[0]
            cv = np.linalg.lstsq(Hr, rhs_v, rcond=None)[0]
        if it == 0:
            ru = du - D @ cu
            rv = dv - D @ cv
            rr = np.sqrt(ru * ru + rv * rv)
            w = w0 / (1.0 + (rr / 0.8) ** 2)
    return cu, cv


def _coarse(IA, IB, X, Y, center):
    n = IA.shape[0]
    r2 = (X - center) ** 2 + (Y - center) ** 2
    wt = np.exp(-r2 / (2.0 * 22.0 * 22.0))
    a = IA * wt
    b = IB * wt
    C = sfft.irfft2(
        np.conj(sfft.rfft2(a)) * sfft.rfft2(b), s=(n, n)
    )
    R = 11
    idx = np.arange(-R, R + 1)
    S = C[np.ix_(idx % n, idx % n)]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    ox, oy = _sub_offset(S, i, j)
    u = (j - R) + ox
    v = (i - R) + oy
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    center = (n - 1) / 2.0

    X0 = A - G
    X1 = B - G
    X0 = nd.gaussian_filter(X0, 0.6, mode='nearest') - nd.gaussian_filter(X0, 6.0, mode='nearest')
    X1 = nd.gaussian_filter(X1, 0.6, mode='nearest') - nd.gaussian_filter(X1, 6.0, mode='nearest')
    scale = np.sqrt(0.5 * (np.mean(X0 * X0) + np.mean(X1 * X1))) + 1e-12
    IA = X0 / scale
    IB = X1 / scale

    Y, X = np.mgrid[0:n, 0:n].astype(float)
    u0, v0 = _coarse(IA, IB, X, Y, center)
    cu = np.array([u0, 0.0, 0.0, 0.0, 0.0, 0.0], float)
    cv = np.array([v0, 0.0, 0.0, 0.0, 0.0, 0.0], float)

    xg = (X - center) / 10.0
    yg = (Y - center) / 10.0

    # window width, grid half-spacing, residual search radius
    passes = ((40, 16, 8), (28, 12, 4), (24, 8, 3))

    for W, h, m in passes:
        U = np.clip(_poly(cu, xg, yg), -12.0, 12.0)
        V = np.clip(_poly(cv, xg, yg), -12.0, 12.0)
        Bw = nd.map_coordinates(
            IB,
            [np.clip(Y + V, 0, n - 1), np.clip(X + U, 0, n - 1)],
            order=3, mode='nearest'
        )

        oxs, oys, dus, dvs, wts = [], [], [], [], []
        for oy0 in (-h, 0, h):
            for ox0 in (-h, 0, h):
                cx = center + ox0
                cy = center + oy0
                qx, qy, wt = _local_residual(IA, Bw, cx, cy, W, m)

                xs = (ox0 + qx) / 10.0
                ys = (oy0 + qy) / 10.0
                un = qx + _poly(cu, xs, ys)
                vn = qy + _poly(cv, xs, ys)

                oxs.append(ox0)
                oys.append(oy0)
                dus.append(un)
                dvs.append(vn)
                wts.append(wt)

        dus = np.asarray(dus, float)
        dvs = np.asarray(dvs, float)
        wts = np.asarray(wts, float)
        if np.sum(wts) > 1e-6:
            cu, cv = _fit_poly(oxs, oys, dus, dvs, wts)

    # Final deformation and robust affine Lucas-Kanade residual refinement.
    U = np.clip(_poly(cu, xg, yg), -12.0, 12.0)
    V = np.clip(_poly(cv, xg, yg), -12.0, 12.0)
    Bw = nd.map_coordinates(
        IB,
        [np.clip(Y + V, 0, n - 1), np.clip(X + U, 0, n - 1)],
        order=3, mode='nearest'
    )

    lo, hi = 24, 104
    Al = IA[lo:hi, lo:hi]
    Bl = Bw[lo:hi, lo:hi]
    gxl = np.gradient(Bw, axis=1)[lo:hi, lo:hi]
    gyl = np.gradient(Bw, axis=0)[lo:hi, lo:hi]

    Xl = X[lo:hi, lo:hi]
    Yl = Y[lo:hi, lo:hi]
    dx = Xl - center
    dy = Yl - center
    r2 = dx * dx + dy * dy
    w0 = np.exp(-r2 / (2.0 * 13.0 * 13.0)) * (r2 <= 36.0 * 36.0)
    xs = dx / 10.0
    ys = dy / 10.0

    p = np.zeros(6, dtype=float)
    Hc, Wc = Bl.shape
    for _ in range(5):
        qx = p[0] + p[1] * xs + p[2] * ys
        qy = p[3] + p[4] * xs + p[5] * ys
        rows = Yl + qy - lo
        cols = Xl + qx - lo
        valid = (rows >= 0) & (rows <= Hc - 1) & (cols >= 0) & (cols <= Wc - 1)
        rc = np.clip(rows, 0, Hc - 1)
        cc = np.clip(cols, 0, Wc - 1)

        bs = nd.map_coordinates(Bl, [rc, cc], order=3, mode='nearest')
        gxs = nd.map_coordinates(gxl, [rc, cc], order=3, mode='nearest')
        gys = nd.map_coordinates(gyl, [rc, cc], order=3, mode='nearest')
        r = bs - Al

        wv = w0 * valid
        sc = np.sqrt(np.sum(wv * r * r) / (np.sum(wv) + 1e-9)) + 1e-9
        rob = 1.0 / (1.0 + (r / (2.5 * sc)) ** 2)
        wt = wv * rob

        J = np.stack([
            gxs, gxs * xs, gxs * ys,
            gys, gys * xs, gys * ys
        ], axis=-1).reshape(-1, 6)
        wf = wt.ravel()
        H = J.T @ (J * wf[:, None])
        tr = float(np.trace(H))
        H += np.eye(6) * (1e-7 * max(tr, 1e-9) + 1e-12)
        rhs = J.T @ (wf * r.ravel())
        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
        if not np.all(np.isfinite(dp)):
            break
        dp[0] = np.clip(dp[0], -0.4, 0.4)
        dp[3] = np.clip(dp[3], -0.4, 0.4)
        dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.15, 0.15)
        p += dp
        if abs(dp[0]) + abs(dp[3]) < 1e-4:
            break

    if (not np.all(np.isfinite(p))) or abs(p[0]) > 1.5 or abs(p[3]) > 1.5:
        p[:] = 0.0

    # Mean displacement over the central 10 x 10 pixels.
    o = np.arange(-4.5, 5.0, 1.0)
    odx, ody = np.meshgrid(o, o)
    xs10 = odx / 10.0
    ys10 = ody / 10.0

    qx = p[0] + p[1] * xs10 + p[2] * ys10
    qy = p[3] + p[4] * xs10 + p[5] * ys10
    ux = (odx + qx) / 10.0
    uy = (ody + qy) / 10.0

    abs_u = qx + _poly(cu, ux, uy)
    abs_v = qy + _poly(cv, ux, uy)

    return float(np.mean(abs_u)), float(np.mean(abs_v))
