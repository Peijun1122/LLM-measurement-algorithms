import numpy as np
from scipy import ndimage as nd


_CENTER = 63.5


def _peak_offset(l, c, r):
    d = float(l - 2.0 * c + r)
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (float(l) - float(r)) / d, -0.5, 0.5))


def _initial_shift(a, b, sigma):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - _CENTER) ** 2 + (Y - _CENTER) ** 2
    sig = float(np.clip(0.82 * sigma, 13.5, 20.0))
    w = np.exp(-r2 / (2.0 * sig * sig))
    aa = a * w
    bb = b * w
    aa -= aa.mean()
    bb -= bb.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2
    R = 10
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    py = c0 - R + j
    px = c0 - R + i
    sx = _peak_offset(C[py, px - 1], C[py, px], C[py, px + 1])
    sy = _peak_offset(C[py - 1, px], C[py, px], C[py + 1, px])
    return float(px - c0 + sx), float(py - c0 + sy)


def _count_peaks(img):
    s = nd.gaussian_filter(img, 0.6, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-9:
        return 0
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > med + 2.9 * mad)
    mask[:2, :] = False
    mask[-2:, :] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0
    rr = (ys - _CENTER) ** 2 + (xs - _CENTER) ** 2
    return int(np.sum(rr <= 32.0 * 32.0))


def _basis(X, Y, M, extent):
    # Bilinear nodal basis on an M x M grid centred on the target point.
    spacing = 2.0 * extent / float(M - 1)
    x0 = _CENTER - extent
    tx = np.clip((X - x0) / spacing, 0.0, float(M - 1))
    ty = np.clip((Y - x0) / spacing, 0.0, float(M - 1))
    ix = np.floor(tx).astype(int)
    iy = np.floor(ty).astype(int)
    ix = np.clip(ix, 0, M - 2)
    iy = np.clip(iy, 0, M - 2)
    fx = tx - ix
    fy = ty - iy
    N = X.size
    B = np.zeros((N, M * M), dtype=float)
    rows = np.arange(N)
    i00 = iy * M + ix
    i01 = iy * M + (ix + 1)
    i10 = (iy + 1) * M + ix
    i11 = (iy + 1) * M + (ix + 1)
    B[rows, i00] = (1.0 - fy) * (1.0 - fx)
    B[rows, i01] = (1.0 - fy) * fx
    B[rows, i10] = fy * (1.0 - fx)
    B[rows, i11] = fy * fx
    return B


def _difference_penalty(M):
    N = M * M
    rows = []
    # Horizontal and vertical second differences.
    for i in range(M):
        for j in range(1, M - 1):
            r = np.zeros(N)
            r[i * M + j - 1] = 1.0
            r[i * M + j] = -2.0
            r[i * M + j + 1] = 1.0
            rows.append(r)
    for i in range(1, M - 1):
        for j in range(M):
            r = np.zeros(N)
            r[(i - 1) * M + j] = 1.0
            r[i * M + j] = -2.0
            r[(i + 1) * M + j] = 1.0
            rows.append(r)
    # Mixed differences remove the unpenalised xy saddle mode.
    for i in range(M - 1):
        for j in range(M - 1):
            r = np.zeros(N)
            r[i * M + j] = 1.0
            r[i * M + j + 1] = -1.0
            r[(i + 1) * M + j] = -1.0
            r[(i + 1) * M + j + 1] = 1.0
            rows.append(r)
    if not rows:
        return np.zeros((0, N))
    D = np.asarray(rows)
    return D.T @ D


def _resample_grid(U, old_m, new_m, extent):
    if old_m == new_m:
        return U.copy()
    c_old = _CENTER - extent
    sp_old = 2.0 * extent / float(old_m - 1)
    nodes = np.linspace(_CENTER - extent, _CENTER + extent, new_m)
    t = np.clip((nodes - c_old) / sp_old, 0.0, float(old_m - 1))
    i0 = np.clip(np.floor(t).astype(int), 0, old_m - 2)
    f = t - i0
    v0 = U[i0[:, None], i0[None, :]]
    v1 = U[i0[:, None], (i0 + 1)[None, :]]
    v2 = U[(i0 + 1)[:, None], i0[None, :]]
    v3 = U[(i0 + 1)[:, None], (i0 + 1)[None, :]]
    fx = f[None, :]
    fy = f[:, None]
    return ((1.0 - fy) * ((1.0 - fx) * v0 + fx * v1) +
            fy * ((1.0 - fx) * v2 + fx * v3))


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    n = A.shape[0]

    # Remove camera-side background and residual slow illumination.
    a = A - G
    b = B - G
    a = a - nd.gaussian_filter(a, 7.0, mode='nearest')
    b = b - nd.gaussian_filter(b, 7.0, mode='nearest')
    a -= np.median(a)
    b -= np.median(b)
    a = nd.gaussian_filter(a, 0.42, mode='nearest')
    b = nd.gaussian_filter(b, 0.42, mode='nearest')

    sc = np.sqrt(0.5 * (np.mean(a * a) + np.mean(b * b)))
    if not np.isfinite(sc) or sc < 1e-10:
        return 0.0, 0.0
    a /= sc
    b /= sc

    # Estimate local tracer density to choose a safe central bandwidth.
    npk = 0.5 * (_count_peaks(a) + _count_peaks(b))
    if npk < 3.0:
        sigma = 25.0
    else:
        sigma = 32.0 * np.sqrt(20.0 / npk)
    sigma = float(np.clip(sigma, 11.5, 25.0))

    u0, v0 = _initial_shift(a, b, sigma)

    Y, X = np.mgrid[:n, :n].astype(float)
    extent = float(np.clip(2.35 * sigma, 30.0, 58.0))
    final_m = 5 if (sigma <= 20.0 and npk >= 14.0) else 3

    stages = (
        (3,       1.10, 4, float(np.clip(1.28 * sigma, 20.0, 34.0))),
        (final_m, 0.40, 4, float(np.clip(1.06 * sigma, 16.0, 30.0))),
        (final_m, 0.00, 5, sigma),
    )

    Ug = np.full((3, 3), u0, dtype=float)
    Vg = np.full((3, 3), v0, dtype=float)
    cur_m = 3
    penalty_cache = {}

    for M, blur, iterations, sp_sig in stages:
        if M != cur_m:
            Ug = _resample_grid(Ug, cur_m, M, extent)
            Vg = _resample_grid(Vg, cur_m, M, extent)
            cur_m = M

        af = nd.gaussian_filter(a, blur, mode='nearest') if blur > 0.0 else a
        bf = nd.gaussian_filter(b, blur, mode='nearest') if blur > 0.0 else b
        ay, ax = np.gradient(af)
        bcoef = nd.spline_filter(bf, order=3, mode='nearest')

        R = int(np.ceil(2.8 * sp_sig))
        R = min(max(R, 10), n // 2)
        y0 = max(0, n // 2 - R)
        y1 = min(n, n // 2 + R)
        x0 = max(0, n // 2 - R)
        x1 = min(n, n // 2 + R)

        sl = (slice(y0, y1), slice(x0, x1))
        Xc = X[sl]
        Yc = Y[sl]
        shape = Xc.shape
        afc = af[sl]
        axc = ax[sl]
        ayc = ay[sl]

        r2 = (Xc - _CENTER) ** 2 + (Yc - _CENTER) ** 2
        w0 = np.exp(-r2 / (2.0 * sp_sig * sp_sig)).ravel()

        Bmat = _basis(Xc.ravel(), Yc.ravel(), M, extent)
        nnode = M * M
        if M not in penalty_cache:
            penalty_cache[M] = _difference_penalty(M)
        DTD = penalty_cache[M]

        for _ in range(iterations):
            Uarr = (Bmat @ Ug.ravel()).reshape(shape)
            Varr = (Bmat @ Vg.ravel()).reshape(shape)
            xx = Xc + Uarr
            yy = Yc + Varr

            bw = nd.map_coordinates(
                bcoef, [yy, xx], order=3, mode='nearest', prefilter=False
            )
            by, bx = np.gradient(bw)
            gx = 0.5 * (axc + bx)
            gy = 0.5 * (ayc + by)
            r = bw - afc

            ins = (
                (xx >= 0.5) & (xx <= n - 1.5) &
                (yy >= 0.5) & (yy <= n - 1.5)
            )
            rflat = r.ravel()
            ins_flat = ins.ravel()
            vals = rflat[ins_flat]
            if vals.size < 12:
                break
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            scale = max(mad, 1e-3)
            robust = 1.0 / (1.0 + (rflat / (2.5 * scale)) ** 2)
            ww = w0 * ins_flat * robust

            gxf = gx.ravel()
            gyf = gy.ravel()

            Hu = Bmat.T @ (Bmat * (ww * gxf * gxf)[:, None])
            Huv = Bmat.T @ (Bmat * (ww * gxf * gyf)[:, None])
            Hv = Bmat.T @ (Bmat * (ww * gyf * gyf)[:, None])
            gu = Bmat.T @ (ww * rflat * gxf)
            gv = Bmat.T @ (ww * rflat * gyf)

            tr = float(np.trace(Hu) + np.trace(Hv)) + 1e-12
            avg = tr / (2.0 * nnode)
            lam = 0.22 * avg / 6.0
            ridge = 2.0e-4 * avg + 1e-10

            Hu = Hu + lam * DTD
            Hv = Hv + lam * DTD

            H = np.block([[Hu, Huv], [Huv.T, Hv]])
            H += np.eye(2 * nnode) * ridge
            rhs = np.concatenate((gu, gv))

            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]

            if not np.all(np.isfinite(dp)):
                break
            du = np.clip(dp[:nnode].reshape(M, M), -0.9, 0.9)
            dv = np.clip(dp[nnode:].reshape(M, M), -0.9, 0.9)
            Ug = np.clip(Ug + du, -12.0, 12.0)
            Vg = np.clip(Vg + dv, -12.0, 12.0)

            if max(float(np.max(np.abs(du))), float(np.max(np.abs(dv)))) < 2e-3:
                break

    # Exact nodal-model mean over the central 10 x 10 pixels.
    k0 = (n - 10) // 2
    Xb = X[k0:k0 + 10, k0:k0 + 10].ravel()
    Yb = Y[k0:k0 + 10, k0:k0 + 10].ravel()
    Bc = _basis(Xb, Yb, final_m, extent)
    um = float(np.mean(Bc @ Ug.ravel()))
    vm = float(np.mean(Bc @ Vg.ravel()))
    return float(np.clip(um, -9.5, 9.5)), float(np.clip(vm, -9.5, 9.5))
