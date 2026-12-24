import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(ac, bc, sigma=13.0, R=11):
    n = ac.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sigma * sigma))
    aa = (ac - ac.mean()) * win
    bb = (bc - bc.mean()) * win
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


def _ncc_patch(a, b, cx, cy, bcx, bcy, W, R):
    n = a.shape[0]
    h = W // 2
    ay0, ay1 = cy - h, cy + h + 1
    ax0, ax1 = cx - h, cx + h + 1
    by0, by1 = bcy - h - R, bcy + h + R + 1
    bx0, bx1 = bcx - h - R, bcx + h + R + 1
    if min(ay0, ax0, by0, bx0) < 0 or max(ay1, ax1, by1, bx1) > n:
        return 0.0, 0.0, 0.0

    P = a[ay0:ay1, ax0:ax1]
    P0 = P - P.mean()
    pa = np.sqrt((P0 * P0).sum()) + 1e-12
    reg = b[by0:by1, bx0:bx1]

    Wn = 2 * R + 1
    v = np.lib.stride_tricks.sliding_window_view(reg, (W, W))
    v2 = v.reshape(Wn, Wn, W * W)
    v2 = v2 - v2.mean(axis=2, keepdims=True)
    nb = np.sqrt((v2 * v2).sum(axis=2)) + 1e-12
    C = (v2 @ P0.ravel()) / (pa * nb)

    iy, ix = np.unravel_index(np.argmax(C), C.shape)
    pk = float(C[iy, ix])
    dx = _p3(C[iy, ix - 1], pk, C[iy, ix + 1]) if 0 < ix < 2 * R else 0.0
    dy = _p3(C[iy - 1, ix], pk, C[iy + 1, ix]) if 0 < iy < 2 * R else 0.0

    du = (bcx - cx) + (ix - R) + dx
    dv = (bcy - cy) + (iy - R) + dy
    q = max(pk, 0.01) ** 3
    if ix == 0 or ix == 2 * R or iy == 0 or iy == 2 * R:
        q *= 0.05
    return float(du), float(dv), float(q)


def _grid_ncc(a, b, xs, ys, W, R, su=0.0, sv=0.0, W2=None, thr=0.012):
    nx, ny = len(xs), len(ys)
    gu = np.zeros((ny, nx), dtype=float)
    gv = np.zeros((ny, nx), dtype=float)
    gw = np.zeros((ny, nx), dtype=float)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            x = int(x)
            y = int(y)
            bcx = int(np.round(x + su))
            bcy = int(np.round(y + sv))
            du, dv, q = _ncc_patch(a, b, x, y, bcx, bcy, W, R)
            if W2 is not None and q < thr:
                du2, dv2, q2 = _ncc_patch(a, b, x, y, bcx, bcy, W2, R)
                if q2 > q:
                    du, dv, q = du2, dv2, q2
            gu[j, i] = du
            gv[j, i] = dv
            gw[j, i] = q
    return gu, gv, gw


def _robust_weights(gu, gv, gw, thr):
    mu = nd.median_filter(gu, size=3, mode='nearest')
    mv = nd.median_filter(gv, size=3, mode='nearest')
    dev = np.sqrt((gu - mu) ** 2 + (gv - mv) ** 2)
    w = gw / (1.0 + (dev / thr) ** 2)
    bad = (np.abs(gu) > 11.0) | (np.abs(gv) > 11.0)
    w = np.where(bad, w * 0.01, w)
    return w


def _fill_dense(shape, xs, ys, gu, gv, gw, sigma):
    yy, xx = np.meshgrid(ys, xs, indexing='ij')
    U = np.zeros(shape, dtype=float)
    V = np.zeros(shape, dtype=float)
    Wt = np.zeros(shape, dtype=float)
    U[yy, xx] = gu * gw
    V[yy, xx] = gv * gw
    Wt[yy, xx] = gw
    den = nd.gaussian_filter(Wt, sigma, mode='constant')
    U = nd.gaussian_filter(U, sigma, mode='constant') / (den + 1e-12)
    V = nd.gaussian_filter(V, sigma, mode='constant') / (den + 1e-12)
    return U, V


def _fit_local_quadratic(xx, yy, uu, vv, w):
    X = (xx.ravel() - 63.5) / 10.0
    Y = (yy.ravel() - 63.5) / 10.0
    B = np.stack(
        [np.ones_like(X), X, Y, X * X, X * Y, Y * Y], axis=1
    )
    w0 = w.ravel().copy()
    ww = w0.copy()
    cu = cv = None
    for it in range(3):
        H = B.T @ (B * ww[:, None])
        tr = float(np.trace(H)) / 6.0 + 1e-12
        reg = np.array([1e-9, 1e-7, 1e-7, 1e-4, 1e-4, 1e-4]) * tr
        H = H + np.diag(reg) + np.eye(6) * 1e-12
        cu = np.linalg.solve(H, B.T @ (ww * uu.ravel()))
        cv = np.linalg.solve(H, B.T @ (ww * vv.ravel()))
        if it < 2:
            ru = uu.ravel() - B @ cu
            rv = vv.ravel() - B @ cv
            res = np.sqrt(ru * ru + rv * rv)
            med = float(np.median(res))
            mad = 1.4826 * float(np.median(np.abs(res - med)))
            sc = max(mad, 0.025)
            ww = w0 / (1.0 + (res / (3.0 * sc)) ** 2)
    return cu, cv


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a = A - G
    b = B - G
    q = np.concatenate([a.ravel(), b.ravel()])
    m = float(np.median(q))
    a -= m
    b -= m
    sc = 1.4826 * float(np.median(np.abs(q - m))) + 1e-9
    a /= sc
    b /= sc

    # Band-pass to isolate 2-3 px particles and suppress residual camera-side structure.
    a_s = nd.gaussian_filter(a, 0.7, mode='nearest')
    b_s = nd.gaussian_filter(b, 0.7, mode='nearest')
    a = a_s - nd.gaussian_filter(a, 6.0, mode='nearest')
    b = b_s - nd.gaussian_filter(b, 6.0, mode='nearest')

    # Coarse centre-weighted initialization.
    k = (a.shape[0] - 64) // 2
    ac = a[k:k + 64, k:k + 64]
    bc = b[k:k + 64, k:k + 64]
    a0 = nd.gaussian_filter(ac, 0.8, mode='nearest')
    b0 = nd.gaussian_filter(bc, 0.8, mode='nearest')
    u0, v0 = _init_shift(a0, b0, sigma=13.0, R=11)

    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)

    # Pass 1: broad local correlations.
    xs1 = np.arange(34, 95, 10)
    ys1 = np.arange(34, 95, 10)
    gu1, gv1, gw1 = _grid_ncc(a, b, xs1, ys1, 31, 5, u0, v0)
    gw1 = _robust_weights(gu1, gv1, gw1, 2.0)
    U1, V1 = _fill_dense(a.shape, xs1, ys1, gu1, gv1, gw1, 5.5)

    bw1 = nd.map_coordinates(b, [Y + V1, X + U1], order=3, mode='nearest')

    # Pass 2: medium windows on residual displacement.
    xs2 = np.arange(40, 89, 4)
    ys2 = np.arange(40, 89, 4)
    ru2, rv2, gw2 = _grid_ncc(a, bw1, xs2, ys2, 21, 3)
    yy2, xx2 = np.meshgrid(ys2, xs2, indexing='ij')
    tu2 = U1[yy2, xx2] + ru2
    tv2 = V1[yy2, xx2] + rv2
    gw2 = _robust_weights(tu2, tv2, gw2, 1.5)
    dU2, dV2 = _fill_dense(a.shape, xs2, ys2, ru2, rv2, gw2, 3.2)
    U2 = U1 + dU2
    V2 = V1 + dV2

    bw2 = nd.map_coordinates(b, [Y + V2, X + U2], order=3, mode='nearest')

    # Pass 3: small local windows around centre, adaptive fallback for sparse/dim.
    xs3 = np.arange(52, 77, 3)
    ys3 = np.arange(52, 77, 3)
    ru3, rv3, gw3 = _grid_ncc(
        a, bw2, xs3, ys3, 17, 3, W2=25, thr=0.012
    )
    yy3, xx3 = np.meshgrid(ys3, xs3, indexing='ij')
    tu3 = U2[yy3, xx3] + ru3
    tv3 = V2[yy3, xx3] + rv3

    w3 = _robust_weights(tu3, tv3, gw3, 1.5)
    spatial = np.exp(
        -((xx3 - 63.5) ** 2 + (yy3 - 63.5) ** 2) / (2.0 * 9.0 * 9.0)
    )
    w3 = w3 * spatial

    cu, cv = _fit_local_quadratic(xx3, yy3, tu3, tv3, w3)

    # Mean over central 10x10 has E[(x-63.5)^2] = 8.25; normalized by 10^2.
    f = 8.25 / 100.0
    uc = float(cu[0] + f * (cu[3] + cu[5]))
    vc = float(cv[0] + f * (cv[3] + cv[5]))
    uc = float(np.clip(uc, -10.0, 10.0))
    vc = float(np.clip(vc, -10.0, 10.0))
    return uc, vc
