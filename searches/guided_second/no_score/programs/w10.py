import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    x = np.asarray(I, dtype=np.float64) - np.asarray(G, dtype=np.float64)
    x = nd.gaussian_filter(x, 0.65, mode='nearest')
    x = x - nd.gaussian_filter(x, 5.0, mode='nearest')
    return x


def _subpar(l, mid, r):
    den = l - 2.0 * mid + r
    if den < -1e-14:
        return float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
    return 0.0


def _cc(ap, bp, win, m, thr):
    W = ap.shape[0]
    aa = (ap - ap.mean()) * win
    bb = (bp - bp.mean()) * win
    Fa = np.fft.rfft2(aa)
    Fb = np.fft.rfft2(bb)
    C = np.fft.fftshift(np.fft.irfft2(np.conj(Fa) * Fb, s=(W, W)))
    c = W // 2
    lo = c - m
    hi = c + m + 1
    S = C[lo:hi, lo:hi]
    jj, ii = np.unravel_index(int(np.argmax(S)), S.shape)
    j = lo + jj
    i = lo + ii
    sd = float(C.std()) + 1e-12
    z = float((C[j, i] - C.mean()) / sd)
    if z < thr:
        return 0.0, 0.0
    dx = _subpar(C[j, i - 1], C[j, i], C[j, i + 1]) if 0 < i < W - 1 else 0.0
    dy = _subpar(C[j - 1, i], C[j, i], C[j + 1, i]) if 0 < j < W - 1 else 0.0
    return float(i - c + dx), float(j - c + dy)


def _grid_piv(A, B, centers, W, m, thr):
    K = len(centers)
    U = np.zeros((K, K), dtype=np.float64)
    V = np.zeros((K, K), dtype=np.float64)
    win = np.outer(np.hanning(W), np.hanning(W))
    h = 0.5 * (W - 1)
    for r, cy in enumerate(centers):
        y0 = int(round(cy - h))
        for c, cx in enumerate(centers):
            x0 = int(round(cx - h))
            ap = A[y0:y0 + W, x0:x0 + W]
            bp = B[y0:y0 + W, x0:x0 + W]
            du, dv = _cc(ap, bp, win, m, thr)
            U[r, c] = du
            V[r, c] = dv
    return U, V


def _lk(a, b, u, v, sig, iters, clamp, maxd):
    n, m = a.shape
    Y, X = np.mgrid[:n, :m].astype(np.float64)
    ay, ax = np.gradient(a)
    for _ in range(iters):
        bw = nd.map_coordinates(b, [Y + v, X + u], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - a

        med = np.median(r)
        mad = 1.4826 * np.median(np.abs(r - med)) + 1e-8
        rms = np.sqrt(np.mean(r * r)) + 1e-8
        c = max(3.0 * mad, 0.35 * rms, 0.04)
        w = 1.0 / (1.0 + (r / c) ** 2)

        valid = (X + u >= 0.0) & (X + u <= m - 1.0) & (Y + v >= 0.0) & (Y + v <= n - 1.0)
        w *= valid

        stack = np.stack((
            w * gx * gx,
            w * gx * gy,
            w * gy * gy,
            w * gx * r,
            w * gy * r
        ), axis=0)
        S = nd.gaussian_filter(stack, sigma=(0.0, sig, sig), mode='nearest', truncate=2.5)
        sxx, sxy, syy, sxt, syt = S

        reg = 0.03 * (sxx + syy) + 1e-6
        axx = sxx + reg
        ayy = syy + reg
        det = axx * ayy - sxy * sxy + 1e-20

        du = -(ayy * sxt - sxy * syt) / det
        dv = -(axx * syt - sxy * sxt) / det
        du = np.clip(du, -clamp, clamp) * valid
        dv = np.clip(dv, -clamp, clamp) * valid

        u = np.clip(u + du, -maxd, maxd)
        v = np.clip(v + dv, -maxd, maxd)
    return u, v


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)
    sc = np.sqrt(0.5 * (np.mean(a * a) + np.mean(b * b))) + 1e-9
    a /= sc
    b /= sc

    Y, X = np.mgrid[:128, :128].astype(np.float64)

    c1 = 63.5 + np.arange(-2, 3, dtype=np.float64) * 22.0
    Ug, Vg = _grid_piv(a, b, c1, 40, 10, 2.2)
    Ug = np.clip(Ug, -8.5, 8.5)
    Vg = np.clip(Vg, -8.5, 8.5)

    sp1 = 22.0
    R1 = (Y - c1[0]) / sp1
    C1 = (X - c1[0]) / sp1
    u0 = nd.map_coordinates(Ug, [R1, C1], order=1, mode='nearest')
    v0 = nd.map_coordinates(Vg, [R1, C1], order=1, mode='nearest')

    bw = nd.map_coordinates(b, [Y + v0, X + u0], order=3, mode='nearest')

    c2 = 63.5 + np.arange(-2, 3, dtype=np.float64) * 8.0
    Urg, Vrg = _grid_piv(a, bw, c2, 24, 8, 2.5)

    GY, GX = np.meshgrid(c2, c2, indexing='ij')
    ub = nd.map_coordinates(u0, [GY, GX], order=1, mode='nearest')
    vb = nd.map_coordinates(v0, [GY, GX], order=1, mode='nearest')
    U2 = np.clip(ub + Urg, -8.5, 8.5)
    V2 = np.clip(vb + Vrg, -8.5, 8.5)

    sp2 = 8.0
    R2 = (Y - c2[0]) / sp2
    C2 = (X - c2[0]) / sp2
    ur = nd.map_coordinates(U2, [R2, C2], order=1, mode='nearest')
    vr = nd.map_coordinates(V2, [R2, C2], order=1, mode='nearest')

    rad = np.maximum(np.abs(Y - 63.5), np.abs(X - 63.5))
    ww = np.clip((24.0 - rad) / 8.0, 0.0, 1.0)
    u = ww * ur + (1.0 - ww) * u0
    v = ww * vr + (1.0 - ww) * v0

    u, v = _lk(a, b, u, v, 3.2, 4, 0.65, 8.7)
    u, v = _lk(a, b, u, v, 2.4, 3, 0.45, 8.7)

    uu = float(np.mean(u[59:69, 59:69]))
    vv = float(np.mean(v[59:69, 59:69]))
    return uu, vv
