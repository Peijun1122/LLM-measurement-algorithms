import numpy as np
from scipy import ndimage as nd


def _sub3(l, c, r):
    eps = 1e-12
    pos = (c > eps) & (l > 1e-3 * c) & (r > 1e-3 * c)
    ll = np.log(np.maximum(l, eps))
    lc = np.log(np.maximum(c, eps))
    lr = np.log(np.maximum(r, eps))
    den = ll - 2.0 * lc + lr
    safe = np.where(np.abs(den) > 1e-10, den, 1.0)
    dg = np.where(np.abs(den) > 1e-10, 0.5 * (ll - lr) / safe, 0.0)
    denq = l - 2.0 * c + r
    safeq = np.where(np.abs(denq) > 1e-12, denq, 1.0)
    dq = np.where(np.abs(denq) > 1e-12, 0.5 * (l - r) / safeq, 0.0)
    d = np.where(pos & (np.abs(dg) < 1.0), dg, dq)
    return np.clip(d, -0.8, 0.8)


def _corr_nodes(A, B, cy, cx, n, sigma, m):
    K = cy.size
    topy = np.clip(np.rint(cy - (n - 1) / 2.0).astype(int), 0, A.shape[0] - n)
    topx = np.clip(np.rint(cx - (n - 1) / 2.0).astype(int), 0, A.shape[1] - n)
    yy = topy[:, None, None] + np.arange(n)[None, :, None]
    xx = topx[:, None, None] + np.arange(n)[None, None, :]
    pa = A[yy, xx].astype(float)
    pb = B[yy, xx].astype(float)

    ax = np.arange(n) - (n - 1) / 2.0
    win = np.exp(-0.5 * (ax[None, :] ** 2 + ax[:, None] ** 2) / (sigma * sigma))
    sw = win.sum() + 1e-12
    pa = (pa - (pa * win[None]).sum((1, 2), keepdims=True) / sw) * win[None]
    pb = (pb - (pb * win[None]).sum((1, 2), keepdims=True) / sw) * win[None]

    normA = np.sqrt((pa * pa).sum((1, 2)))
    normB = np.sqrt((pb * pb).sum((1, 2)))

    P = 64
    ap = np.zeros((K, P, P), dtype=float)
    bp = np.zeros((K, P, P), dtype=float)
    ap[:, :n, :n] = pa
    bp[:, :n, :n] = pb

    FA = np.fft.rfft2(ap, axes=(-2, -1))
    FB = np.fft.rfft2(bp, axes=(-2, -1))
    C = np.fft.irfft2(np.conj(FA) * FB, s=(P, P), axes=(-2, -1))
    C = np.fft.fftshift(C, axes=(-2, -1))

    ctr = P // 2
    sub = C[:, ctr - m:ctr + m + 1, ctr - m:ctr + m + 1]
    L = 2 * m + 1
    flat = sub.reshape(K, -1)
    idx = np.argmax(flat, axis=1)
    iy = idx // L
    ix = idx % L
    py = iy + ctr - m
    px = ix + ctr - m
    kk = np.arange(K)

    c0 = C[kk, py, px]
    cl = C[kk, py, px - 1]
    cr = C[kk, py, px + 1]
    cd = C[kk, py - 1, px]
    cu = C[kk, py + 1, px]

    dx = _sub3(cl, c0, cr)
    dy = _sub3(cd, c0, cu)
    du = ix - m + dx
    dv = iy - m + dy

    mn = sub.mean((1, 2))
    sd = sub.std((1, 2)) + 1e-12
    z = (c0 - mn) / sd
    conf = c0 / (normA * normB + 1e-12)

    base = (c0 > 0) & (normA > 0) & (normB > 0) & (
        ((z > 4.0) & (conf > 0.06)) | ((z > 3.0) & (conf > 0.25))
    )
    boundary = (ix == 0) | (ix == 2 * m) | (iy == 0) | (iy == 2 * m)
    valid = base & (~boundary | (conf > 0.25))
    return du, dv, conf, z, valid


def _expand_grid(grid, offsets, c, Y, X):
    step = float(offsets[1] - offsets[0])
    start = c + offsets[0]
    gy = (Y - start) / step
    gx = (X - start) / step
    return nd.map_coordinates(grid, [gy, gx], order=1, mode='nearest')


def _lk_refine(A, B, U, V, Y, X, sigma):
    U = U.copy()
    V = V.copy()
    c = 63.5
    mask = (np.abs(X - c) < 28.0) & (np.abs(Y - c) < 28.0)

    for _ in range(2):
        Bw = nd.map_coordinates(B, [Y + V, X + U], order=3, mode='nearest')
        gyb, gxb = np.gradient(Bw)
        gya, gxa = np.gradient(A)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)
        r = Bw - A

        Ac = A[32:96, 32:96]
        Bc = Bw[32:96, 32:96]
        rc = r[32:96, 32:96]
        medr = np.median(rc)
        mad = 1.4826 * np.median(np.abs(rc - medr))
        ampA = np.percentile(Ac, 99.5) - np.median(Ac)
        ampB = np.percentile(Bc, 99.5) - np.median(Bc)
        amp = max(ampA, ampB, 0.0)
        sc = max(mad, 0.1 * amp, 1e-9)

        w = 1.0 / (1.0 + (r / (2.5 * sc)) ** 2)
        arr = np.stack(
            [w * gx * gx, w * gx * gy, w * gy * gy, w * gx * r, w * gy * r],
            axis=0,
        )
        S = nd.gaussian_filter(arr, sigma=(0.0, sigma, sigma), mode='nearest')
        Sxx, Sxy, Syy, bx, by = S

        trace = Sxx + Syy
        det = Sxx * Syy - Sxy * Sxy
        denom = det + 1e-3 * trace * trace + 1e-12
        du = (Sxy * by - Syy * bx) / denom
        dv = (Sxy * bx - Sxx * by) / denom

        trmax = np.max(trace[40:88, 40:88]) + 1e-12
        good = (trace > 1e-4 * trmax) & (det > 1e-6 * trace * trace)
        du = np.where(good & mask, np.clip(du, -0.5, 0.5), 0.0)
        dv = np.where(good & mask, np.clip(dv, -0.5, 0.5), 0.0)
        U += du
        V += dv

    return U, V


def estimate(A, B, G):
    A0 = np.asarray(A, dtype=float)
    B0 = np.asarray(B, dtype=float)
    G0 = np.asarray(G, dtype=float)

    Ares = nd.gaussian_filter(A0 - G0, 0.5, mode='nearest')
    Bres = nd.gaussian_filter(B0 - G0, 0.5, mode='nearest')

    Ac = Ares[24:104, 24:104]
    med = np.median(Ac)
    sig = 1.4826 * np.median(np.abs(Ac - med))
    if sig < 1e-6:
        sig = 1e-6
    mx = nd.maximum_filter(Ac, size=3, mode='nearest')
    cnt = int(np.count_nonzero((Ac >= mx) & (Ac > med + 3.5 * sig)))

    if cnt < 40:
        mid_n, fine_n, lk_sigma = 30, 28, 6.0
    elif cnt < 180:
        mid_n, fine_n, lk_sigma = 26, 24, 5.0
    else:
        mid_n, fine_n, lk_sigma = 24, 20, 4.5

    c = 63.5
    Y, X = np.mgrid[:128, :128].astype(float)
    U = np.zeros((128, 128), dtype=float)
    V = np.zeros((128, 128), dtype=float)

    # Pass 1: wide local correlation, search covers the full possible motion.
    off1 = np.arange(-30, 31, 10)
    oy, ox = np.meshgrid(off1, off1, indexing='ij')
    cy = (c + oy).ravel()
    cx = (c + ox).ravel()
    du, dv, conf, z, valid = _corr_nodes(Ares, Bres, cy, cx, 36, 9.0, 8)
    tu = np.where(valid, du, 0.0).reshape(7, 7)
    tv = np.where(valid, dv, 0.0).reshape(7, 7)
    U = _expand_grid(tu, off1, c, Y, X)
    V = _expand_grid(tv, off1, c, Y, X)

    # Pass 2: intermediate deformation.
    off2 = np.arange(-18, 19, 6)
    oy, ox = np.meshgrid(off2, off2, indexing='ij')
    cy = (c + oy).ravel()
    cx = (c + ox).ravel()
    Bw = nd.map_coordinates(Bres, [Y + V, X + U], order=3, mode='nearest')
    pu = nd.map_coordinates(U, [cy, cx], order=1, mode='nearest')
    pv = nd.map_coordinates(V, [cy, cx], order=1, mode='nearest')
    du, dv, conf, z, valid = _corr_nodes(
        Ares, Bw, cy, cx, mid_n, mid_n / 4.0, 6
    )
    tu = np.where(valid, pu + du, pu).reshape(7, 7)
    tv = np.where(valid, pv + dv, pv).reshape(7, 7)
    U2 = _expand_grid(tu, off2, c, Y, X)
    V2 = _expand_grid(tv, off2, c, Y, X)

    # Pass 3: fine deformation around the centre.
    off3 = np.arange(-8, 9, 4)
    oy, ox = np.meshgrid(off3, off3, indexing='ij')
    cy = (c + oy).ravel()
    cx = (c + ox).ravel()
    Bw = nd.map_coordinates(Bres, [Y + V2, X + U2], order=3, mode='nearest')
    pu = nd.map_coordinates(U2, [cy, cx], order=1, mode='nearest')
    pv = nd.map_coordinates(V2, [cy, cx], order=1, mode='nearest')
    du, dv, conf, z, valid = _corr_nodes(
        Ares, Bw, cy, cx, fine_n, fine_n / 4.0, 4
    )
    tu = np.where(valid, pu + du, pu).reshape(5, 5)
    tv = np.where(valid, pv + dv, pv).reshape(5, 5)
    U3 = _expand_grid(tu, off3, c, Y, X)
    V3 = _expand_grid(tv, off3, c, Y, X)

    dist = np.maximum(np.abs(X - c), np.abs(Y - c))
    wblend = np.clip((9.0 - dist) / 2.0, 0.0, 1.0)
    U = wblend * U3 + (1.0 - wblend) * U2
    V = wblend * V3 + (1.0 - wblend) * V2

    # Robust local gradient refinement.
    U, V = _lk_refine(Ares, Bres, U, V, Y, X, lk_sigma)

    return float(np.mean(U[59:69, 59:69])), float(np.mean(V[59:69, 59:69]))
