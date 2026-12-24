import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(ac, bc, sigma=8.0, R=11):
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
    u = i - R + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v = j - R + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(u), float(v)


def _axis_catmull(n, nn=4):
    h = (n - 1.0) / (nn - 1.0)
    x = np.arange(n, dtype=float) / h
    ii = np.floor(x).astype(int)
    ii = np.clip(ii, 0, nn - 2)
    t = x - ii

    c0 = -0.5 * t ** 3 + t ** 2 - 0.5 * t
    c1 = 1.5 * t ** 3 - 2.5 * t ** 2 + 1.0
    c2 = -1.5 * t ** 3 + 2.0 * t ** 2 + 0.5 * t
    c3 = 0.5 * t ** 3 - 0.5 * t ** 2
    cs = np.stack([c0, c1, c2, c3], axis=1)

    W = np.zeros((n, nn), dtype=float)
    for row in range(n):
        base = ii[row] - 1
        for k in range(4):
            idx = base + k
            cc = cs[row, k]
            if idx < 0:
                W[row, 0] += 2.0 * cc
                W[row, 1] -= cc
            elif idx >= nn:
                W[row, nn - 1] += 2.0 * cc
                W[row, nn - 2] -= cc
            else:
                W[row, idx] += cc
    return W


def _basis_2d(n, nn=4):
    Wy = _axis_catmull(n, nn)
    Wx = _axis_catmull(n, nn)
    B = (Wy[:, None, :, None] * Wx[None, :, None, :]).reshape(n * n, nn * nn)
    return B


def _difference_penalties(nn=4):
    rows2 = []
    rows3 = []

    def add_row(lst, entries):
        r = np.zeros(nn * nn, dtype=float)
        for idx, val in entries:
            r[idx] += val
        nrm = float(np.linalg.norm(r))
        if nrm > 1e-12:
            lst.append(r / nrm)

    # Horizontal differences along each node row.
    for y in range(nn):
        off = y * nn
        for k in range(nn - 2):
            add_row(rows2, [(off + k, 1.0),
                            (off + k + 1, -2.0),
                            (off + k + 2, 1.0)])
        for k in range(nn - 3):
            add_row(rows3, [(off + k, 1.0),
                            (off + k + 1, -3.0),
                            (off + k + 2, 3.0),
                            (off + k + 3, -1.0)])

    # Vertical differences along each node column.
    for x in range(nn):
        for k in range(nn - 2):
            add_row(rows2, [((k) * nn + x, 1.0),
                            ((k + 1) * nn + x, -2.0),
                            ((k + 2) * nn + x, 1.0)])
        for k in range(nn - 3):
            add_row(rows3, [((k) * nn + x, 1.0),
                            ((k + 1) * nn + x, -3.0),
                            ((k + 2) * nn + x, 3.0),
                            ((k + 3) * nn + x, -1.0)])

    D2 = np.asarray(rows2, dtype=float)
    D3 = np.asarray(rows3, dtype=float)
    return D2.T @ D2, D3.T @ D3


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a_full = A - G
    b_full = B - G
    med = 0.5 * (float(np.median(a_full)) + float(np.median(b_full)))
    a_full -= med
    b_full -= med

    q = np.concatenate([a_full.ravel(), b_full.ravel()])
    sc0 = 1.4826 * float(np.median(np.abs(q - np.median(q)))) + 1e-9
    a_full /= sc0
    b_full /= sc0

    # Tightly centre-weighted correlation on the central 48 x 48 pixels.
    k48 = (a_full.shape[0] - 48) // 2
    ac48 = a_full[k48:k48 + 48, k48:k48 + 48]
    bc48 = b_full[k48:k48 + 48, k48:k48 + 48]
    a_init = nd.gaussian_filter(ac48, 1.0, mode='nearest')
    b_init = nd.gaussian_filter(bc48, 1.0, mode='nearest')
    u0, v0 = _init_shift(a_init, b_init, sigma=8.0, R=11)

    # Central 56 x 56 crop carrying the registration context.
    n = 56
    kc = (a_full.shape[0] - n) // 2
    ac = a_full[kc:kc + n, kc:kc + n]
    bc = b_full[kc:kc + n, kc:kc + n]

    Bmat = _basis_2d(n, 4)
    Bc_rows = Bmat.reshape(n, n, 16)
    # Central 10 x 10 pixels: global indices 59..68, local 23..32.
    central_coeffs = Bc_rows[23:33, 23:33, :].reshape(-1, 16).mean(axis=0)

    D2L, D3L = _difference_penalties(4)
    smooth_L = 0.03 * D3L + 0.003 * D2L

    Yg, Xg = np.mgrid[:n, :n].astype(float)
    cxy = (n - 1.0) / 2.0
    rr = (Xg - cxy) ** 2 + (Yg - cxy) ** 2

    pu = np.full(16, u0, dtype=float)
    pv = np.full(16, v0, dtype=float)

    stages = (
        (1.4, 14.0, 8, 1),
        (0.7, 12.0, 6, 1),
        (0.0, 10.0, 6, 3),
    )

    for sg, sw, iters, order in stages:
        aa = nd.gaussian_filter(ac, sg, mode='nearest') if sg > 0 else ac
        bb = nd.gaussian_filter(bc, sg, mode='nearest') if sg > 0 else bc

        w0 = np.exp(-rr / (2.0 * sw * sw))
        wsum = float(w0.sum()) + 1e-12
        gya, gxa = np.gradient(aa)

        for _ in range(iters):
            U = (Bmat @ pu).reshape(n, n)
            V = (Bmat @ pv).reshape(n, n)

            bw = nd.map_coordinates(
                bb, [Yg + V, Xg + U], order=order, mode='nearest'
            )
            r = bw - aa

            scale = np.sqrt(float((w0 * r * r).sum()) / wsum) + 1e-5
            w = w0 / (1.0 + (r / (2.6 * scale)) ** 2)

            gyb, gxb = np.gradient(bw)
            gx = (0.5 * (gxa + gxb)).ravel()
            gy = (0.5 * (gya + gyb)).ravel()

            J = np.empty((n * n, 32), dtype=float)
            J[:, :16] = gx[:, None] * Bmat
            J[:, 16:] = gy[:, None] * Bmat

            wr = w.ravel()
            rr0 = r.ravel()
            H = J.T @ (J * wr[:, None])
            g = J.T @ (wr * rr0)

            data_tr = float(np.trace(H)) / 32.0 + 1e-12
            H[:16, :16] += smooth_L * data_tr
            H[16:, 16:] += smooth_L * data_tr
            H += np.eye(32) * (1e-9 * data_tr + 1e-14)

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break

            dpu = np.clip(dp[:16], -1.0, 1.0)
            dpv = np.clip(dp[16:], -1.0, 1.0)
            pu = np.clip(pu + dpu, -12.0, 12.0)
            pv = np.clip(pv + dpv, -12.0, 12.0)

            if max(float(np.max(np.abs(dpu))),
                   float(np.max(np.abs(dpv)))) < 2e-3:
                break

    u_c = float(central_coeffs @ pu)
    v_c = float(central_coeffs @ pv)
    return u_c, v_c
