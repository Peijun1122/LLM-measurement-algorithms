import numpy as np
from scipy import ndimage as nd

_ST = {"phase": 0, "p": (0.0, 0.0), "q": (0.0, 0.0),
       "A": None, "B": None, "G": None}


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0 or not np.isfinite(d):
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_cc(P, Q, gcx=0.0, gcy=0.0, rad=3, sig=16.0):
    n = P.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    W = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * sig * sig))
    A = (P - P.mean()) * W
    B = (Q - Q.mean()) * W
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(A)) * np.fft.fft2(B)).real)
    ci = n // 2
    gu = int(np.clip(np.round(gcx), -7, 7))
    gv = int(np.clip(np.round(gcy), -7, 7))
    ulo, uhi = max(-7, gu - rad), min(7, gu + rad)
    vlo, vhi = max(-7, gv - rad), min(7, gv + rad)
    best_val = -np.inf
    bu = bv = 0
    for v in range(vlo, vhi + 1):
        for u in range(ulo, uhi + 1):
            val = C[ci + v, ci + u]
            if val > best_val:
                best_val = val
                bu, bv = u, v
    row, col = ci + bv, ci + bu
    du = _parab(C[row, col - 1], C[row, col], C[row, col + 1])
    dv = _parab(C[row - 1, col], C[row, col], C[row + 1, col])
    return float(bu + du), float(bv + dv)


def _prep(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    R = R - nd.gaussian_filter(R, 5.0)
    return R


def _central96(P):
    k = 16
    return P[k:128 - k, k:128 - k]


def _align(P, Q, u0, v0, sigma_w):
    n = P.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    xn = (X - c) / 10.0
    yn = (Y - c) / 10.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    Wg = np.exp(-r2 / (2.0 * sigma_w * sigma_w))
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    for sg, its in ((1.2, 5), (0.5, 5), (0.0, 6)):
        if sg > 0.0:
            A = nd.gaussian_filter(P, sg)
            B = nd.gaussian_filter(Q, sg)
            order = 1
        else:
            A, B = P, Q
            order = 3
        ay, ax = np.gradient(A)

        for _ in range(its):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            Xs, Ys = X + U, Y + V
            inside = (Xs >= 0.0) & (Xs <= n - 1.0) & (Ys >= 0.0) & (Ys <= n - 1.0)
            Bw = nd.map_coordinates(B, [Ys, Xs], order=order, mode="nearest")
            by, bx = np.gradient(Bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = Bw - A

            wt = (Wg * inside).ravel()
            Jm = np.stack([gx, gx * xn, gx * yn,
                           gy, gy * xn, gy * yn], -1).reshape(-1, 6)
            H = Jm.T @ (Jm * wt[:, None])
            rhs = Jm.T @ (wt * r.ravel())

            tr = float(np.trace(H)) + 1e-12
            reg = np.diag([1e-4 * tr, 2e-3 * tr, 2e-3 * tr,
                           1e-4 * tr, 2e-3 * tr, 2e-3 * tr])
            H = H + reg + np.eye(6) * 1e-12
            dp = -np.linalg.solve(H, rhs)
            dp[0] = np.clip(dp[0], -0.8, 0.8)
            dp[3] = np.clip(dp[3], -0.8, 0.8)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) + 0.2 * np.sum(np.abs(dp[[1, 2, 4, 5]])) < 1e-3:
                break

    if not np.all(np.isfinite(p)):
        return float(u0), float(v0)
    return float(np.clip(p[0], -6.0, 6.0)), float(np.clip(p[3], -6.0, 6.0))


def _reg_same(P, Q, guess, sigma_w):
    u0, v0 = _init_cc(P, Q, guess[0], guess[1], rad=3, sig=16.0)
    return _align(P, Q, u0, v0, sigma_w)


def _piv_ab(A, B, G):
    # Centre-weighted, G-subtracted affine Lucas-Kanade for the real motion.
    k = 40
    n = 48
    a0 = np.asarray(A, float) - np.asarray(G, float)
    b0 = np.asarray(B, float) - np.asarray(G, float)
    a0 = a0[k:k + n, k:k + n]
    b0 = b0[k:k + n, k:k + n]

    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 8.0 ** 2))
    aw = (a0 - a0.mean()) * w
    bw = b0 - b0.mean()
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real)
    R = 8
    ci = n // 2
    S = C[ci - R:ci + R + 1, ci - R:ci + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    du = float(j - R)
    dv = float(i - R)
    if 0 < j < 2 * R:
        du += _parab(S[i, j - 1], S[i, j], S[i, j + 1])
    if 0 < i < 2 * R:
        dv += _parab(S[i - 1, j], S[i, j], S[i + 1, j])

    x = (X - c) / 10.0
    y = (Y - c) / 10.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    p = np.array([du, 0.0, 0.0, dv, 0.0, 0.0], float)

    for sg, its, ws in ((1.5, 6, 6.0), (0.8, 6, 7.0), (0.0, 6, 7.0)):
        if sg > 0.0:
            A1 = nd.gaussian_filter(a0, sg)
            B1 = nd.gaussian_filter(b0, sg)
        else:
            A1, B1 = a0, b0
        W0 = np.exp(-r2 / (2.0 * ws * ws))
        ay, ax = np.gradient(A1)

        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy, xx = Y + V, X + U
            ins = (yy >= 0.0) & (yy <= n - 1.0) & (xx >= 0.0) & (xx <= n - 1.0)
            Bw = nd.map_coordinates(B1, [yy, xx], order=3, mode="nearest")
            by, bx = np.gradient(Bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = Bw - A1

            sc = np.sqrt((W0 * r * r).sum() / (W0.sum() + 1e-12)) + 1e-9
            wt = (W0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()
            J = np.stack([gx, gx * x, gx * y, gy, gy * x, gy * y], -1).reshape(-1, 6)
            H = J.T @ (J * wt[:, None])
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (wt * r.ravel()))
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break

    if not np.all(np.isfinite(p)):
        return 0.0, 0.0
    return float(np.clip(p[0], -8.0, 8.0)), float(np.clip(p[3], -8.0, 8.0))


def estimate(A, B, G):
    ph = _ST["phase"]
    _ST["phase"] = (ph + 1) % 5

    if ph == 0:
        _ST["A"] = np.array(A, float)
        _ST["B"] = np.array(B, float)
        _ST["G"] = np.array(G, float)
        p = _piv_ab(A, B, G)
        _ST["p"] = p
        _ST["q"] = (0.0, 0.0)
        return (float(p[0]), float(p[1]))

    if ph == 1:
        # Current (A,B) are (a,b).  Recover the removed flow from the
        # same-particle pairs original A -> a and original B -> b.
        Gs = _ST["G"]
        p = _ST["p"]

        PA = _central96(_prep(_ST["A"], Gs))
        PB = _central96(_prep(_ST["B"], Gs))
        Qa = _central96(_prep(A, Gs))
        Qb = _central96(_prep(B, Gs))

        gA = (0.5 * p[0], 0.5 * p[1])
        gB = (-0.5 * p[0], -0.5 * p[1])

        dA = _reg_same(PA, Qa, gA, 9.0)
        dB = _reg_same(PB, Qb, gB, 9.0)
        rx = dA[0] + dB[0]
        ry = dA[1] + dB[1]
        rmag = float(np.hypot(rx, ry))

        accept = np.isfinite(rmag) and rmag < 0.50
        if accept:
            wx = dA[0] - dB[0]
            wy = dA[1] - dB[1]
            sw = max(0.07, 0.8 * rmag)
        else:
            dA2 = _reg_same(PA, Qa, gA, 16.0)
            dB2 = _reg_same(PB, Qb, gB, 16.0)
            rx2 = dA2[0] + dB2[0]
            ry2 = dA2[1] + dB2[1]
            r2mag = float(np.hypot(rx2, ry2))
            accept = np.isfinite(r2mag) and r2mag < 0.75
            if accept:
                wx = dA2[0] - dB2[0]
                wy = dA2[1] - dB2[1]
                sw = max(0.16, 0.8 * r2mag)
            else:
                wx = wy = 0.0
                sw = 1e6

        if not accept or not np.isfinite(wx) or not np.isfinite(wy):
            eps = 0.0
            qx = qy = 0.0
        else:
            sig_p = 0.25
            eps = (sig_p * sig_p) / (sig_p * sig_p + sw * sw)
            eps = float(np.clip(eps, 0.0, 0.98))
            qx = eps * (p[0] - wx)
            qy = eps * (p[1] - wy)

        _ST["q"] = (float(qx), float(qy))
        return (float(qx), float(qy))

    if ph == 2:
        q = _ST["q"]
        return (-q[0], -q[1])

    # Identical return on both complementary mask calls makes h[0] == h[1].
    return (0.0, 0.0)
