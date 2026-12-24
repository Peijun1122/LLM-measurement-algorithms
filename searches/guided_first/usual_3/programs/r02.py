import numpy as np
from scipy import ndimage as nd


def _boxsum(ip, W, M):
    return (ip[W:W + M, W:W + M] - ip[0:M, W:W + M]
            - ip[W:W + M, 0:M] + ip[0:M, 0:M])


def _para(l, m, r):
    den = l - 2.0 * m + r
    if den < -1e-12:
        v = 0.5 * (l - r) / den
        if v > 0.5:
            v = 0.5
        elif v < -0.5:
            v = -0.5
        return float(v)
    return 0.0


def _local(a, b, ox, oy, W, R=10):
    n = a.shape[0]
    c0 = n // 2
    ys = c0 + int(round(oy)) - W // 2
    xs = c0 + int(round(ox)) - W // 2
    if ys < 0 or xs < 0 or ys + W > n or xs + W > n:
        return None

    P = a[ys:ys + W, xs:xs + W].astype(float, copy=True)
    P -= P.mean()
    ep = float((P * P).sum())
    if ep < 1e-10:
        return None

    S = W + 2 * R
    y0, x0 = ys - R, xs - R
    if y0 < 0 or x0 < 0 or y0 + S > n or x0 + S > n:
        return None
    Q = b[y0:y0 + S, x0:x0 + S]

    N = 64
    while N < S:
        N *= 2

    FQ = np.fft.fft2(Q, s=(N, N))
    FP = np.fft.fft2(P, s=(N, N))
    C = np.fft.ifft2(FQ * np.conj(FP)).real

    M = 2 * R + 1
    C = C[:M, :M]

    ip = np.zeros((S + 1, S + 1), float)
    ip[1:, 1:] = Q
    ip = np.cumsum(np.cumsum(ip, axis=0), axis=1)
    sb = _boxsum(ip, W, M)

    ip2 = np.zeros((S + 1, S + 1), float)
    ip2[1:, 1:] = Q * Q
    ip2 = np.cumsum(np.cumsum(ip2, axis=0), axis=1)
    sb2 = _boxsum(ip2, W, M)

    var = sb2 - sb * sb / float(W * W)
    var = np.maximum(var, 1e-7 * np.maximum(sb2, 1e-12))
    Z = C / np.sqrt(ep * var + 1e-30)

    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    zmax = float(Z[j, i])

    tmp = Z.copy()
    j0, j1 = max(0, j - 3), min(M, j + 4)
    i0, i1 = max(0, i - 3), min(M, i + 4)
    tmp[j0:j1, i0:i1] = -1e9
    second = float(tmp.max()) if tmp.size > (j1 - j0) * (i1 - i0) else -1.0
    prom = zmax - second

    q = max(prom, 0.0) ** 2 * max(zmax, 0.0)
    if zmax <= 0.02:
        q = 0.0
    if i == 0 or i == M - 1 or j == 0 or j == M - 1:
        q *= 0.02

    dx = float(i - R) + _para(Z[j, max(i - 1, 0)], Z[j, i],
                               Z[j, min(i + 1, M - 1)])
    dy = float(j - R) + _para(Z[max(j - 1, 0), i], Z[j, i],
                               Z[min(j + 1, M - 1), i])
    return float(dx), float(dy), float(q)


def _wmed(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    tot = float(cw[-1]) if cw.size else 0.0
    if tot <= 1e-15:
        return 0.0
    k = int(np.searchsorted(cw, 0.5 * tot))
    k = min(max(k, 0), len(o) - 1)
    return float(v[o[k]])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    a = A - G
    b = B - G
    a -= np.median(a)
    b -= np.median(b)

    # remove residual slow illumination variation, then suppress noise
    a = a - nd.gaussian_filter(a, 5.0)
    b = b - nd.gaussian_filter(b, 5.0)
    a = nd.gaussian_filter(a, 0.9)
    b = nd.gaussian_filter(b, 0.9)

    pts = []
    outer = (-16, -8, 0, 8, 16)
    for oy in outer:
        for ox in outer:
            r = _local(a, b, ox, oy, 24, 10)
            if r is not None and r[2] > 0.0:
                pts.append((float(ox), float(oy), r[0], r[1], r[2]))

    inner = (-8, 0, 8)
    for oy in inner:
        for ox in inner:
            r = _local(a, b, ox, oy, 16, 10)
            if r is not None and r[2] > 0.0:
                pts.append((float(ox), float(oy), r[0], r[1], 0.5 * r[2]))

    if len(pts) < 4:
        g = _local(a, b, 0, 0, 48, 10)
        if g is not None and np.isfinite(g[0]) and np.isfinite(g[1]):
            return float(g[0]), float(g[1])
        if pts:
            arr = np.array(pts)
            w = arr[:, 4]
            sw = w.sum() + 1e-12
            return float((w * arr[:, 2]).sum() / sw), float((w * arr[:, 3]).sum() / sw)
        return 0.0, 0.0

    arr = np.array(pts, float)
    px, py, uu, vv, q = arr.T
    qmax = float(q.max()) + 1e-12
    q = q / qmax
    bw = np.exp(-(px * px + py * py) / (2.0 * 11.0 * 11.0))
    w0 = bw * np.maximum(q, 1e-6)

    Amat = np.column_stack([np.ones(len(px)), px / 10.0, py / 10.0])
    dvec = np.column_stack([uu, vv])

    p = np.zeros((3, 2), float)
    p[0, 0] = _wmed(uu, w0)
    p[0, 1] = _wmed(vv, w0)

    for _ in range(5):
        pred = Amat @ p
        res = np.sqrt((uu - pred[:, 0]) ** 2 + (vv - pred[:, 1]) ** 2)
        rob = 1.0 / (1.0 + (res / 1.2) ** 2)
        w = w0 * rob
        sw = float(w.sum()) + 1e-12
        H = Amat.T @ (Amat * w[:, None])
        H[0, 0] += 1e-9
        H[1, 1] += 0.04 * sw
        H[2, 2] += 0.04 * sw
        rhs = Amat.T @ (dvec * w[:, None])
        try:
            p = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            swv = np.sqrt(np.maximum(w, 0.0))
            p = np.linalg.lstsq(Amat * swv[:, None], dvec * swv[:, None], rcond=None)[0]

    u0, v0 = float(p[0, 0]), float(p[0, 1])
    if not (np.isfinite(u0) and np.isfinite(v0)) or abs(u0) > 12.0 or abs(v0) > 12.0:
        g = _local(a, b, 0, 0, 48, 10)
        if g is not None and np.isfinite(g[0]) and np.isfinite(g[1]):
            return float(g[0]), float(g[1])
        sw = float(w0.sum()) + 1e-12
        u0 = float((w0 * uu).sum() / sw)
        v0 = float((w0 * vv).sum() / sw)
    return u0, v0
