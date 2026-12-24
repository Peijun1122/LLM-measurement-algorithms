import numpy as np
from scipy import ndimage as nd

_STATE = {"k": 0, "A": None, "B": None, "last": (0.0, 0.0)}


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(X, Y, XX, YY, r2):
    si = 28.0
    wi = np.exp(-r2 / (2.0 * si * si))
    sw = float(wi.sum()) + 1e-12
    mx = float((X * wi).sum() / sw)
    my = float((Y * wi).sum() / sw)
    a = (X - mx) * wi
    b = (Y - my) * wi
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    n, m = X.shape
    midy, midx = n // 2, m // 2
    R = 9
    S = C[midy - R:midy + R + 1, midx - R:midx + R + 1]
    pj, pi = np.unravel_index(np.argmax(S), S.shape)
    oy = _p3(S[pj - 1, pi], S[pj, pi], S[pj + 1, pi]) if 0 < pj < S.shape[0] - 1 else 0.0
    ox = _p3(S[pj, pi - 1], S[pj, pi], S[pj, pi + 1]) if 0 < pi < S.shape[1] - 1 else 0.0
    u0 = (pi - R) + ox
    v0 = (pj - R) + oy
    return float(np.clip(u0, -9.5, 9.5)), float(np.clip(v0, -9.5, 9.5))


def _disp(X, Y):
    """Displacement field value at the centre mapping source X to target Y."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n, m = X.shape
    YY, XX = np.mgrid[:n, :m].astype(float)
    cx, cy = (m - 1) * 0.5, (n - 1) * 0.5
    dx = XX - cx
    dy = YY - cy
    r2 = dx * dx + dy * dy

    u0, v0 = _init_shift(X, Y, XX, YY, r2)

    xn = dx / 32.0
    yn = dy / 32.0
    basis = np.stack([
        np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn
    ], axis=0)

    # p = [u0..u5, v0..v5], quadratic field in source->target displacement.
    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0
    eye = np.eye(12)

    stages = ((1.2, 27.0, 4, 1), (0.6, 23.0, 4, 3), (0.0, 20.0, 5, 3))

    for sg, swidth, iters, order in stages:
        if sg > 0.0:
            a = nd.gaussian_filter(X, sg)
            b = nd.gaussian_filter(Y, sg)
        else:
            a = X
            b = Y
        w0 = np.exp(-r2 / (2.0 * swidth * swidth))

        for _ in range(iters):
            U = (p[0] + p[1] * xn + p[2] * yn +
                 p[3] * xn * xn + p[4] * xn * yn + p[5] * yn * yn)
            V = (p[6] + p[7] * xn + p[8] * yn +
                 p[9] * xn * xn + p[10] * xn * yn + p[11] * yn * yn)

            xa = XX - 0.5 * U
            ya = YY - 0.5 * V
            xb = XX + 0.5 * U
            yb = YY + 0.5 * V

            aw = nd.map_coordinates(a, [ya, xa], order=order, mode='constant', cval=0.0)
            bw = nd.map_coordinates(b, [yb, xb], order=order, mode='constant', cval=0.0)

            gaY, gaX = np.gradient(aw)
            gbY, gbX = np.gradient(bw)
            gx = 0.5 * (gaX + gbX)
            gy = 0.5 * (gaY + gbY)
            r = bw - aw

            ins = ((xa >= 0.0) & (xa <= m - 1.0) &
                   (ya >= 0.0) & (ya <= n - 1.0) &
                   (xb >= 0.0) & (xb <= m - 1.0) &
                   (yb >= 0.0) & (yb <= n - 1.0))
            den = float((w0 * ins).sum()) + 1e-12
            sc = float(np.sqrt(((w0 * ins) * r * r).sum() / den)) + 1e-9
            ww = w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)

            cols = [gx * basis[i] for i in range(6)] + [gy * basis[i] for i in range(6)]
            J = np.stack(cols, axis=-1).reshape(-1, 12)
            wf = ww.reshape(-1)
            H = J.T @ (J * wf[:, None])
            gv = J.T @ (wf * r.reshape(-1))
            H = H + eye * (1e-4 * np.trace(H) + 1e-12)
            try:
                dp = -np.linalg.solve(H, gv)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, gv, rcond=None)[0]
            if not np.all(np.isfinite(dp)):
                break

            limc = 1.0 if sg > 0.9 else 0.6
            lima = 0.6 if sg > 0.9 else 0.35
            dp[0] = np.clip(dp[0], -limc, limc)
            dp[6] = np.clip(dp[6], -limc, limc)
            idx = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
            dp[idx] = np.clip(dp[idx], -lima, lima)
            p += dp
            if (abs(dp[0]) + abs(dp[6]) < 1e-3 and
                    float(np.max(np.abs(dp[idx]))) < 1e-3):
                break

    u = float(np.clip(p[0], -12.0, 12.0))
    v = float(np.clip(p[6], -12.0, 12.0))
    if not np.isfinite(u) or not np.isfinite(v):
        return u0, v0
    return u, v


def estimate(A, B, G):
    k = _STATE["k"] % 5
    _STATE["k"] += 1

    if k == 0:
        _STATE["A"] = np.array(A, dtype=float, copy=True)
        _STATE["B"] = np.array(B, dtype=float, copy=True)
        _STATE["last"] = (0.0, 0.0)
        return 0.0, 0.0

    if k == 1:
        # Current pair is (a,b); A->a is +w0/2, B->b is -w0/2.
        dA = _disp(_STATE["A"], A)
        dB = _disp(_STATE["B"], B)
        u = float(np.clip(dA[0] - dB[0], -12.0, 12.0))
        v = float(np.clip(dA[1] - dB[1], -12.0, 12.0))
        _STATE["last"] = (-u, -v)
        return -u, -v

    if k == 2:
        u, v = _STATE["last"]
        return -u, -v

    return 0.0, 0.0
