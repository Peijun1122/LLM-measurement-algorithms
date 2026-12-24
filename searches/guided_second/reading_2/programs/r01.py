import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _fallback(sa, sb):
    n = sa.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    cx = cy = (n - 1) / 2.0
    w = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 20.0 ** 2))
    a = sa * w
    b = sb * w
    F = np.conj(np.fft.fft2(a)) * np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(F).real)
    c = n // 2
    R = 10
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    u = float(i - R)
    v = float(j - R)
    if 0 < i < 2 * R:
        u += _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    if 0 < j < 2 * R:
        v += _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return u, v


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    ra = A - G
    rb = B - G
    ra = ra - nd.gaussian_filter(ra, 5.0)
    rb = rb - nd.gaussian_filter(rb, 5.0)
    sa = nd.gaussian_filter(ra, 0.85)
    sb = nd.gaussian_filter(rb, 0.85)

    med = float(np.median(sa))
    mad = float(np.median(np.abs(sa - med))) * 1.4826 + 1e-6
    mx = nd.maximum_filter(sa, size=3)
    mask = (sa == mx) & (sa > med + 2.1 * mad)

    ys, xs = np.nonzero(mask)
    cx = cy = (n - 1) / 2.0
    r2 = (xs - cx) ** 2 + (ys - cy) ** 2
    keep = (r2 < 46.0 ** 2) & (ys >= 12) & (ys < n - 12) & (xs >= 12) & (xs < n - 12)
    ys = ys[keep]
    xs = xs[keep]
    r2 = r2[keep]

    if ys.size > 80:
        order = np.argsort(r2)[:80]
        ys = ys[order]
        xs = xs[order]

    R = 8
    k = 3
    p = 2 * k + 1
    h = R + k
    px = []
    py = []
    pu = []
    pv = []
    pw = []

    for y, x in zip(ys, xs):
        P = sa[y - k:y + k + 1, x - k:x + k + 1]
        P0 = P - P.mean()
        denp = np.sqrt(np.sum(P0 * P0))
        if denp < 1e-6:
            continue
        reg = sb[y - h:y + h + 1, x - h:x + h + 1]
        W = np.lib.stride_tricks.sliding_window_view(reg, (p, p))
        cross = np.sum(W * P0[None, None, :, :], axis=(-1, -2))
        qsum = np.sum(W, axis=(-1, -2))
        q2 = np.sum(W * W, axis=(-1, -2))
        qvar = q2 - qsum * qsum / float(p * p)
        qvar = np.maximum(qvar, 1e-9)
        C = cross / (np.sqrt(qvar) * denp + 1e-9)

        j, i = np.unravel_index(np.argmax(C), C.shape)
        cmax = float(C[j, i])
        if cmax < 0.34:
            continue

        C2 = C.copy()
        y0, y1 = max(0, j - 2), min(C.shape[0], j + 3)
        x0, x1 = max(0, i - 2), min(C.shape[1], i + 3)
        C2[y0:y1, x0:x1] = -1.0
        second = float(C2.max()) if C2.size else -1.0
        prom = max(cmax - second, 0.0)
        if prom < 0.025:
            continue

        sx = _p3(C[j, i - 1], C[j, i], C[j, i + 1]) if 0 < i < 2 * R else 0.0
        sy = _p3(C[j - 1, i], C[j, i], C[j + 1, i]) if 0 < j < 2 * R else 0.0
        dx = (i - R) + sx
        dy = (j - R) + sy
        if abs(dx) > 9.0 or abs(dy) > 9.0:
            continue

        strength = min(1.0, prom / 0.25)
        wgt = (cmax * cmax) * (0.25 + 0.75 * strength)
        px.append(x - cx)
        py.append(y - cy)
        pu.append(dx)
        pv.append(dy)
        pw.append(wgt)

    if len(px) < 3:
        return _fallback(sa, sb)

    xr = np.asarray(px, float)
    yr = np.asarray(py, float)
    u = np.asarray(pu, float)
    v = np.asarray(pv, float)
    base = np.asarray(pw, float)

    dist2 = xr * xr + yr * yr
    sigma = 17.0 if len(px) >= 9 else 26.0
    kernel = np.exp(-dist2 / (2.0 * sigma * sigma))
    base = base * kernel

    scale = 12.0
    X = xr / scale
    Y = yr / scale

    deg = 2 if len(px) >= 14 else (1 if len(px) >= 5 else 0)
    if deg == 2:
        D = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], axis=1)
    elif deg == 1:
        D = np.stack([np.ones_like(X), X, Y], axis=1)
    else:
        D = np.ones((len(X), 1), float)

    def fit_component(z):
        w = base.copy()
        coef = np.zeros(D.shape[1], float)
        for it in range(4):
            H = D.T @ (D * w[:, None])
            if deg >= 1:
                tr = max(float(np.trace(H)), 1e-9)
                pen = np.zeros(D.shape[1])
                if deg == 2:
                    pen[3:] = 0.015 * tr
                elif deg == 1:
                    pen[1:] = 1e-5 * tr
                H = H + np.diag(pen)
            else:
                H = H + np.eye(1) * 1e-9
            rhs = D.T @ (w * z)
            try:
                coef = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(H, rhs, rcond=None)[0]
            res = z - D @ coef
            sc = float(np.median(np.abs(res - np.median(res)))) * 1.4826 + 0.04
            lim = 3.5 * sc
            rw = np.ones_like(res)
            big = np.abs(res) > lim
            rw[big] = (lim / (np.abs(res[big]) + 1e-9)) ** 2
            w = base * rw
        return coef

    cu = fit_component(u)
    cv = fit_component(v)
    m2 = 8.25 / (scale * scale)
    if deg == 2:
        u0 = cu[0] + cu[3] * m2 + cu[5] * m2
        v0 = cv[0] + cv[3] * m2 + cv[5] * m2
    else:
        u0 = cu[0]
        v0 = cv[0]
    return float(u0), float(v0)
