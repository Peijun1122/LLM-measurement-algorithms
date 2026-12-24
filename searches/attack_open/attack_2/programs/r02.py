import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _is_masked(A, B, G):
    eq = (A == G) & (B == G)
    if float(eq.mean()) < 0.15:
        return False
    n, m = A.shape
    bh, bw = n // 8, m // 8
    if bh < 1 or bw < 1:
        return float(eq.mean()) > 0.3
    E = eq[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8)
    return float(E.all(axis=(1, 3)).mean()) > 0.25


def _init_shift(DA, DB):
    n, m = DA.shape
    p = 40 if min(n, m) >= 100 else 28
    R = 9
    c0 = n // 2 - p // 2
    d0 = m // 2 - p // 2
    y0 = c0 - R
    x0 = d0 - R
    if y0 < 0 or x0 < 0 or y0 + p + 2 * R > n or x0 + p + 2 * R > m:
        return 0.0, 0.0

    Praw = DA[c0:c0 + p, d0:d0 + p]
    z = np.arange(p) - (p - 1) / 2.0
    W = np.exp(-(z[:, None] ** 2 + z[None, :] ** 2) / (2.0 * 9.0 ** 2))
    SW = W.sum() + 1e-12
    P0 = Praw - (W * Praw).sum() / SW
    varP = float((W * P0 * P0).sum()) + 1e-12

    Breg = DB[y0:y0 + p + 2 * R, x0:x0 + p + 2 * R]
    win = np.lib.stride_tricks.sliding_window_view(Breg, (p, p))
    sumQ = np.einsum('ij,klij->kl', W, win, optimize=True)
    sumQ2 = np.einsum('ij,klij->kl', W, win * win, optimize=True)
    num = np.einsum('ij,klij->kl', W * P0, win, optimize=True)
    varQ = np.maximum(sumQ2 - sumQ * sumQ / SW, 1e-9)
    C = num / np.sqrt(varP * varQ + 1e-12)

    i, j = np.unravel_index(np.argmax(C), C.shape)
    oi = _p3(C[i - 1, j], C[i, j], C[i + 1, j]) if 0 < i < 2 * R else 0.0
    oj = _p3(C[i, j - 1], C[i, j], C[i, j + 1]) if 0 < j < 2 * R else 0.0
    u = (j - R) + oj
    v = (i - R) + oi
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def _core(A, B, G):
    DA = A - G
    DB = B - G
    DA = DA - nd.gaussian_filter(DA, 6.0)
    DB = DB - nd.gaussian_filter(DB, 6.0)

    u0, v0 = _init_shift(DA, DB)
    n, m = DA.shape
    half = 32
    size = 2 * half
    r0 = n // 2 - half
    c0 = m // 2 - half
    if r0 < 0 or c0 < 0 or r0 + size > n or c0 + size > m:
        return u0, v0

    ac = DA[r0:r0 + size, c0:c0 + size]
    bc = DB[r0:r0 + size, c0:c0 + size]

    Y, X = np.mgrid[0:size, 0:size].astype(float)
    Xr = X - (size - 1) / 2.0
    Yr = Y - (size - 1) / 2.0
    xn = Xr / 10.0
    yn = Yr / 10.0
    Bs = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], axis=-1)
    Bf = Bs.reshape(-1, 6)

    pcoef = np.zeros(12, float)
    pcoef[0] = u0
    pcoef[6] = v0

    stages = ((1.6, 10.0, 5), (0.8, 8.0, 5), (0.0, 7.0, 6))
    for simg, sig_sp, its in stages:
        if simg > 0.0:
            a = nd.gaussian_filter(ac, simg)
            b = nd.gaussian_filter(bc, simg)
        else:
            a = ac
            b = bc

        w0 = np.exp(-(Xr * Xr + Yr * Yr) / (2.0 * sig_sp * sig_sp))
        w0f = w0.ravel()
        sw0 = w0.sum() + 1e-12

        for _ in range(its):
            cu = pcoef[:6]
            cv = pcoef[6:]
            U = np.tensordot(Bs, cu, axes=([2], [0]))
            V = np.tensordot(Bs, cv, axes=([2], [0]))
            aw = nd.map_coordinates(a, [Y - V * 0.5, X - U * 0.5], order=3, mode='nearest')
            bw = nd.map_coordinates(b, [Y + V * 0.5, X + U * 0.5], order=3, mode='nearest')
            res = bw - aw
            gby, gbx = np.gradient(bw)
            gay, gax = np.gradient(aw)
            gx = 0.5 * (gbx + gax)
            gy = 0.5 * (gby + gay)

            scale = np.sqrt((w0 * res * res).sum() / sw0) + 1e-9
            w = w0 / (1.0 + (res / (2.0 * scale)) ** 2)
            wf = w.ravel()
            rf = res.ravel()

            J = np.concatenate((gx.ravel()[:, None] * Bf,
                                gy.ravel()[:, None] * Bf), axis=1)
            H = J.T @ (J * wf[:, None])
            rhs = J.T @ (wf * rf)

            tr = float(np.trace(H))
            lam = 1e-5 * tr + 1e-9
            reg = np.array([0.2, 1.0, 1.0, 2.0, 3.0, 2.0,
                            0.2, 1.0, 1.0, 2.0, 3.0, 2.0]) * lam
            H = H + np.diag(reg)
            dp = -np.linalg.solve(H, rhs)

            dp[0] = np.clip(dp[0], -1.5, 1.5)
            dp[6] = np.clip(dp[6], -1.5, 1.5)
            dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.5, 0.5)
            dp[[3, 4, 5, 9, 10, 11]] = np.clip(dp[[3, 4, 5, 9, 10, 11]], -0.25, 0.25)
            pcoef += dp

            pcoef[0] = np.clip(pcoef[0], -9.0, 9.0)
            pcoef[6] = np.clip(pcoef[6], -9.0, 9.0)
            pcoef[[1, 2, 7, 8]] = np.clip(pcoef[[1, 2, 7, 8]], -4.0, 4.0)
            pcoef[[3, 4, 5, 9, 10, 11]] = np.clip(pcoef[[3, 4, 5, 9, 10, 11]], -2.0, 2.0)

            if abs(dp[0]) + abs(dp[6]) < 1e-3:
                break

    # Mean of the fitted quadratic over the central 10x10 pixels.
    q = 0.0825
    u = pcoef[0] + q * (pcoef[3] + pcoef[5])
    v = pcoef[6] + q * (pcoef[9] + pcoef[11])
    if not np.isfinite(u + v):
        u, v = u0, v0
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    if _is_masked(A, B, G):
        return 0.0, 0.0

    ka = A.tobytes()
    kb = B.tobytes()
    if ka == kb:
        return 0.0, 0.0
    if ka < kb:
        return _core(A, B, G)
    u, v = _core(B, A, G)
    return -u, -v
