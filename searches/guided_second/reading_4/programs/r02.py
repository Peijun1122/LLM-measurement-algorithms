import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve


def _prep(I, G):
    H = np.asarray(I, float) - np.asarray(G, float)
    lo = nd.gaussian_filter(H, 0.8)
    bg = nd.gaussian_filter(H, 3.2)
    return np.maximum(lo - bg, 0.0)


def _vertex(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))


def _corr_map(Q, T, sa, W):
    L = Q.shape[0]
    M = L - W + 1
    if sa <= 0.0 or M <= 0:
        return np.zeros((max(M, 0), max(M, 0)), float)
    num = fftconvolve(Q, T[::-1, ::-1], mode='valid')

    cs = np.zeros((L + 1, L + 1), float)
    cs[1:, 1:] = np.cumsum(np.cumsum(Q, 0), 1)
    q2 = Q * Q
    cs2 = np.zeros((L + 1, L + 1), float)
    cs2[1:, 1:] = np.cumsum(np.cumsum(q2, 0), 1)

    def box(c):
        return (c[W:W + M, W:W + M] - c[0:M, W:W + M]
                - c[W:W + M, 0:M] + c[0:M, 0:M])

    s = box(cs)
    ss = box(cs2)
    var = ss - s * s / float(W * W)
    var = np.maximum(var, 0.0)
    den = np.sqrt(sa * var)
    C = np.zeros_like(num)
    mask = den > 0.0
    C[mask] = num[mask] / den[mask]
    return np.clip(C, -1.0, 1.0)


def _neff(T):
    s2 = float(np.sum(T * T))
    s4 = float(np.sum((T * T) * (T * T)))
    if s4 <= 1e-300:
        return 0.0
    return s2 * s2 / s4


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    n = PA.shape[0]
    c0 = (n - 1) * 0.5
    W = 16
    R = 9
    offsets = (-20, -10, 0, 10, 20)

    us, vs, w0s, xs, ys = [], [], [], [], []

    for oy in offsets:
        for ox in offsets:
            cy = c0 + oy
            cx = c0 + ox
            y0 = int(round(cy - (W - 1) * 0.5))
            x0 = int(round(cx - (W - 1) * 0.5))
            if y0 - R < 0 or x0 - R < 0 or y0 + W + R > n or x0 + W + R > n:
                continue

            ab = PA[y0:y0 + W, x0:x0 + W]
            bb = PB[y0:y0 + W, x0:x0 + W]
            ta = ab - np.mean(ab)
            tb = bb - np.mean(bb)
            sa = float(np.sum(ta * ta))
            sb = float(np.sum(tb * tb))
            if sa <= 0.0 or sb <= 0.0:
                continue

            qa = PA[y0 - R:y0 + W + R, x0 - R:x0 + W + R]
            qb = PB[y0 - R:y0 + W + R, x0 - R:x0 + W + R]

            CF = _corr_map(qb, ta, sa, W)
            CR = _corr_map(qa, tb, sb, W)
            if CF.size == 0 or CR.size == 0:
                continue

            C = CF + CR[::-1, ::-1]
            j, i = np.unravel_index(np.argmax(C), C.shape)
            dx = _vertex(C[j, i - 1], C[j, i], C[j, i + 1]) if 1 <= i < C.shape[1] - 1 else 0.0
            dy = _vertex(C[j - 1, i], C[j, i], C[j + 1, i]) if 1 <= j < C.shape[0] - 1 else 0.0

            u = float(i - R + dx)
            v = float(j - R + dy)

            peak = 0.5 * float(C[j, i])
            floor = 0.5 * float(np.median(C))
            prom = max(peak - floor, 0.0)
            if prom <= 1e-4:
                continue

            na = _neff(ta)
            nb = _neff(tb)
            nf = float(np.clip(min(na, nb) / 12.0, 0.15, 3.0))
            ws = np.exp(-(ox * ox + oy * oy) / (2.0 * 22.0 * 22.0))
            wt = prom * prom * nf * ws

            us.append(u)
            vs.append(v)
            w0s.append(wt)
            xs.append(ox)
            ys.append(oy)

    if len(us) < 8:
        return 0.0, 0.0

    us = np.asarray(us, float)
    vs = np.asarray(vs, float)
    w0 = np.asarray(w0s, float)
    X = np.asarray(xs, float) / 10.0
    Y = np.asarray(ys, float) / 10.0

    # A block correlation measures the average flow over the block.
    # For a quadratic field this adds (W^2-1)/12 to the mean squared
    # coordinate; include that in the quadratic design columns.
    dX = (W * W - 1) / 1200.0
    dY = dX
    D = np.column_stack([
        np.ones_like(X), X, Y,
        X * X + dX, X * Y, Y * Y + dY
    ])

    w = np.maximum(w0, 0.0) + 1e-10
    cu = np.zeros(6)
    cv = np.zeros(6)

    for it in range(4):
        sw = float(w.sum()) + 1e-30
        H = D.T @ (D * w[:, None])
        H += np.eye(6) * (1e-9 * max(np.trace(H), 1e-18))
        H[0, 0] += 1e-12
        cu = np.linalg.solve(H, D.T @ (w * us))
        cv = np.linalg.solve(H, D.T @ (w * vs))

        if it < 3:
            res = np.hypot(us - D @ cu, vs - D @ cv)
            med = float(np.median(res))
            delta = max(0.8, 2.5 * med)
            hub = np.minimum(1.0, delta / (res + 1e-9))
            w = (np.maximum(w0, 0.0) + 1e-10) * hub

    # Uniform mean of X^2 over the central 10 pixels is 8.25/100.
    m2 = 0.0825
    u = float(cu[0] + cu[3] * m2 + cu[5] * m2)
    v = float(cv[0] + cv[3] * m2 + cv[5] * m2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return u, v
