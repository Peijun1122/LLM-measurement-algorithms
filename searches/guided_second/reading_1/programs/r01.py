import numpy as np
from scipy import ndimage as nd

CX = 63.5
CY = 63.5


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    return nd.gaussian_filter(D, 0.7) - nd.gaussian_filter(D, 3.5)


def _corr_init(A, B):
    n = A.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - CX) ** 2 + (Y - CY) ** 2) / (2.0 * 14.0 * 14.0))
    a = A * w
    b = B * w
    a = a - a.mean()
    b = b - b.mean()
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    c = n // 2
    R = 9
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    ij = np.unravel_index(np.argmax(sub), sub.shape)
    gy = c - R + ij[0]
    gx = c - R + ij[1]
    sx = _p3(C[gy, gx - 1], C[gy, gx], C[gy, gx + 1])
    sy = _p3(C[gy - 1, gx], C[gy, gx], C[gy + 1, gx])
    return float(gx - c + sx), float(gy - c + sy)


def _detect(S, radius=30.0, maxn=500):
    n = S.shape[0]
    med = float(np.median(S))
    noise = 1.4826 * float(np.median(np.abs(S - med))) + 1e-9
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.nonzero((S == mx) & (S > med + 1.3 * noise))
    if len(xs) == 0:
        return np.zeros((0, 2), float)
    keep = (xs - CX) ** 2 + (ys - CY) ** 2 < radius * radius
    xs = xs[keep]
    ys = ys[keep]
    if len(xs) == 0:
        return np.zeros((0, 2), float)
    vals = S[ys, xs]
    order = np.argsort(vals)[::-1]
    out = []
    for k in order:
        x0 = int(xs[k])
        y0 = int(ys[k])
        if x0 < 2 or y0 < 2 or x0 >= n - 2 or y0 >= n - 2:
            continue
        ok = True
        for q in out:
            dx = x0 - q[0]
            dy = y0 - q[1]
            if dx * dx + dy * dy < 4.0:
                ok = False
                break
        if not ok:
            continue
        px = x0 + _p3(S[y0, x0 - 1], S[y0, x0], S[y0, x0 + 1])
        py = y0 + _p3(S[y0 - 1, x0], S[y0, x0], S[y0 + 1, x0])
        out.append((px, py))
        if len(out) >= maxn:
            break
    return np.asarray(out, float) if out else np.zeros((0, 2), float)


def _descriptors(S, pts):
    if len(pts) == 0:
        return np.zeros((0, 25), float)
    off = np.arange(-2, 3)
    dxg, dyg = np.meshgrid(off, off)
    xs = pts[:, 0:1] + dxg.ravel()[None, :]
    ys = pts[:, 1:2] + dyg.ravel()[None, :]
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    fx = xs - x0
    fy = ys - y0
    n = S.shape[0]
    x0 = np.clip(x0, 0, n - 2)
    y0 = np.clip(y0, 0, n - 2)
    v = ((1.0 - fx) * (1.0 - fy) * S[y0, x0]
         + fx * (1.0 - fy) * S[y0, x0 + 1]
         + (1.0 - fx) * fy * S[y0 + 1, x0]
         + fx * fy * S[y0 + 1, x0 + 1])
    v = v - v.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    return v / nrm


def _match(pA, dB, dA, model, sr):
    # dA, dB are descriptor arrays; pA/pB positions are supplied via closure-like arguments
    pass


def _mutual_match(pA, pB, dA, dB, model, sr):
    na = len(pA)
    nb = len(pB)
    if na == 0 or nb == 0:
        return np.zeros((0, 2), float), np.zeros((0, 2), float)
    cu, aux, auy, cv, bvx, bvy = model
    xA = pA[:, 0]
    yA = pA[:, 1]
    xB = pB[:, 0]
    yB = pB[:, 1]
    dx = xB[None, :] - xA[:, None]
    dy = yB[None, :] - yA[:, None]
    mx = 0.5 * (xA[:, None] + xB[None, :]) - CX
    my = 0.5 * (yA[:, None] + yB[None, :]) - CY
    U = cu + aux * mx + auy * my
    V = cv + bvx * mx + bvy * my
    dist2 = (dx - U) ** 2 + (dy - V) ** 2
    corr = dA @ dB.T
    cost = dist2 / (2.0 * 1.1 * 1.1) + 0.55 * (1.0 - corr)
    cost = np.where(dist2 <= sr * sr, cost, np.inf)
    jb = np.argmin(cost, axis=1)
    ib = np.argmin(cost, axis=0)
    ii = np.arange(na)
    good = np.isfinite(cost[ii, jb])
    ii = ii[good]
    jj = jb[good]
    good2 = ib[jj] == ii
    ii = ii[good2]
    jj = jj[good2]
    if len(ii) == 0:
        return np.zeros((0, 2), float), np.zeros((0, 2), float)
    return pA[ii], pB[jj]


def _fit_model(pA, pB):
    n = len(pA)
    if n == 0:
        return None
    xm = 0.5 * (pA[:, 0] + pB[:, 0]) - CX
    ym = 0.5 * (pA[:, 1] + pB[:, 1]) - CY
    u = pB[:, 0] - pA[:, 0]
    v = pB[:, 1] - pA[:, 1]
    r2 = xm * xm + ym * ym
    w0 = np.exp(-r2 / (2.0 * 10.0 * 10.0)) + 1e-6
    w = w0.copy()

    if n < 6:
        su = sv = 0.0
        for _ in range(4):
            sw = w.sum() + 1e-9
            su = float((w * u).sum() / sw)
            sv = float((w * v).sum() / sw)
            res = np.sqrt((u - su) ** 2 + (v - sv) ** 2)
            scale = max(0.12, 1.25 * float(np.median(res)))
            delta = 1.5 * scale
            w = w0 * np.minimum(1.0, delta / (res + 1e-9))
        return (su, 0.0, 0.0, sv, 0.0, 0.0)

    X = np.stack([np.ones(n), xm, ym], axis=1)
    Y = np.stack([u, v], axis=1)
    coef = np.zeros((3, 2), float)
    for _ in range(5):
        H = X.T @ (X * w[:, None])
        lam = 1e-3 * np.trace(H) / 3.0 + 1e-6
        H = H + np.diag([0.0, lam, lam])
        coef = np.linalg.solve(H, X.T @ (w[:, None] * Y))
        pred = X @ coef
        res = np.sqrt(((Y - pred) ** 2).sum(axis=1))
        scale = max(0.12, 1.25 * float(np.median(res)))
        delta = 1.5 * scale
        w = w0 * np.minimum(1.0, delta / (res + 1e-9))
    cu = float(coef[0, 0])
    aux = float(coef[1, 0])
    auy = float(coef[2, 0])
    cv = float(coef[0, 1])
    bvx = float(coef[1, 1])
    bvy = float(coef[2, 1])
    return (cu, aux, auy, cv, bvx, bvy)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    SA = _prep(A, G)
    SB = _prep(B, G)

    u0, v0 = _corr_init(SA, SB)
    pA = _detect(SA)
    pB = _detect(SB)
    if len(pA) == 0 or len(pB) == 0:
        return float(u0), float(v0)

    dA = _descriptors(SA, pA)
    dB = _descriptors(SB, pB)

    model = (u0, 0.0, 0.0, v0, 0.0, 0.0)
    for sr in (3.0, 2.1, 1.7):
        qA, qB = _mutual_match(pA, pB, dA, dB, model, sr)
        if len(qA) >= 3:
            m = _fit_model(qA, qB)
            if m is not None:
                model = m

    return float(model[0]), float(model[3])
