import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-14:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _initial(C, D):
    n = C.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    sig = 11.5
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sig * sig))

    a = (C - C.mean()) * w
    b = D - D.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )

    R = 8
    mid = n // 2
    S = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    iy = min(max(iy, 1), 2 * R - 1)
    ix = min(max(ix, 1), 2 * R - 1)

    u = (ix - R) + _p3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1])
    v = (iy - R) + _p3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix])
    return float(u), float(v)


def _bilinear_basis(n, m):
    # Values of a bilinear control mesh at every pixel of an n x n image.
    c = np.arange(n, dtype=float) * (m - 1) / float(n - 1)
    y, x = np.meshgrid(c, c, indexing='ij')
    x0 = np.minimum(np.floor(x).astype(int), m - 2)
    y0 = np.minimum(np.floor(y).astype(int), m - 2)
    tx = x - x0
    ty = y - y0

    K = m * m
    Phi = np.zeros((n * n, K), dtype=float)
    idx = np.arange(n * n)
    xf = x.ravel()
    yf = y.ravel()
    ix0 = x0.ravel()
    iy0 = y0.ravel()
    tx = tx.ravel()
    ty = ty.ravel()

    for dy, wy in ((0, 1.0 - ty), (1, ty)):
        for dx, wx in ((0, 1.0 - tx), (1, tx)):
            col = (iy0 + dy) * m + (ix0 + dx)
            Phi[idx, col] += wy * wx
    return Phi


def _mesh_penalty(m):
    # Second-difference curvature penalty; affine/shear fields are unpenalized.
    K = m * m
    L = np.zeros((K, K), dtype=float)

    def add(vec, coef):
        v = np.zeros(K, dtype=float)
        for k, a in vec:
            v[k] += a
        L[:] += coef * np.outer(v, v)

    for y in range(m):
        for x in range(m):
            i = y * m + x
            if x + 1 < m:
                j = y * m + x + 1
                add(((i, 1.0), (j, -1.0)), 0.010)
            if y + 1 < m:
                j = (y + 1) * m + x
                add(((i, 1.0), (j, -1.0)), 0.010)
            if 0 < x < m - 1:
                j = y * m + x - 1
                k = y * m + x + 1
                add(((j, 1.0), (i, -2.0), (k, 1.0)), 1.0)
            if 0 < y < m - 1:
                j = (y - 1) * m + x
                k = (y + 1) * m + x
                add(((j, 1.0), (i, -2.0), (k, 1.0)), 1.0)
            if y + 1 < m and x + 1 < m:
                i00 = y * m + x
                i10 = y * m + x + 1
                i01 = (y + 1) * m + x
                i11 = (y + 1) * m + x + 1
                add(((i00, 1.0), (i10, -1.0), (i01, -1.0), (i11, 1.0)), 0.15)

    L += np.eye(K) * 1e-9
    return L


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    RA = A - G
    RB = B - G
    RA -= np.median(RA)
    RB -= np.median(RB)

    # Keep the 2-3 px particle band and suppress camera-side slow structures.
    C = nd.gaussian_filter(RA, 0.50, mode='nearest') - nd.gaussian_filter(RA, 5.2, mode='nearest')
    D = nd.gaussian_filter(RB, 0.50, mode='nearest') - nd.gaussian_filter(RB, 5.2, mode='nearest')
    C -= np.median(C)
    D -= np.median(D)

    u_init, v_init = _initial(C, D)

    n = 72
    start = (128 - n) // 2
    m = 5
    K = m * m
    Phi = _bilinear_basis(n, m)
    L = _mesh_penalty(m)

    # Global coordinates of the analysis patch; B is sampled from the full frame.
    yy, xx = np.mgrid[:n, :n].astype(float)
    Yg = yy + start
    Xg = xx + start
    c = (n - 1) / 2.0
    rr = (xx - c) ** 2 + (yy - c) ** 2

    pu = np.full(K, u_init, dtype=float)
    pv = np.full(K, v_init, dtype=float)

    # sg: image smoothing, sigw: context weight, alpha: mesh curvature strength, its: iterations
    levels = (
        (1.55, 26.0, 0.070, 6),
        (0.78, 22.0, 0.025, 5),
        (0.30, 18.0, 0.010, 5),
    )

    for sg, sigw, alpha, iters in levels:
        a_full = nd.gaussian_filter(C, sg, mode='nearest')
        b_full = nd.gaussian_filter(D, sg, mode='nearest')
        a = a_full[start:start + n, start:start + n]

        gy_full, gx_full = np.gradient(b_full)
        w0 = np.exp(-rr / (2.0 * sigw * sigw)) + 0.02
        order = 3 if sg < 0.5 else 1

        for _ in range(iters):
            U = (Phi @ pu).reshape(n, n)
            V = (Phi @ pv).reshape(n, n)
            coords = [Yg + V, Xg + U]

            bw = nd.map_coordinates(b_full, coords, order=order, mode='nearest')
            gx = nd.map_coordinates(gx_full, coords, order=1, mode='nearest')
            gy = nd.map_coordinates(gy_full, coords, order=1, mode='nearest')

            r = bw - a
            inside = (coords[0] >= 0.0) & (coords[0] <= 127.0) & \
                     (coords[1] >= 0.0) & (coords[1] <= 127.0)

            valid = inside & (w0 > 1e-5)
            if np.count_nonzero(valid) < 30:
                break

            q = float(np.percentile(np.abs(r[valid]), 99.0))
            scale = max(0.42 * q, 1e-7)
            robust = 1.0 / (1.0 + (r / scale) ** 2)
            w = (w0 * inside * robust).ravel()

            gxf = gx.ravel()
            gyf = gy.ravel()
            rf = r.ravel()

            c_xx = w * gxf * gxf
            c_xy = w * gxf * gyf
            c_yy = w * gyf * gyf

            Hxx = Phi.T @ (Phi * c_xx[:, None])
            Hxy = Phi.T @ (Phi * c_xy[:, None])
            Hyy = Phi.T @ (Phi * c_yy[:, None])

            bx = Phi.T @ (w * gxf * rf)
            by = Phi.T @ (w * gyf * rf)

            H = np.empty((2 * K, 2 * K), dtype=float)
            H[:K, :K] = Hxx
            H[:K, K:] = Hxy
            H[K:, :K] = Hxy.T
            H[K:, K:] = Hyy

            mean_diag = (float(np.trace(Hxx)) + float(np.trace(Hyy))) / (2.0 * K)
            lam = alpha * max(mean_diag, 1e-9)
            ridge = 1e-4 * max(mean_diag, 1e-9) + 1e-12

            H[:K, :K] += lam * L
            H[K:, K:] += lam * L
            H[np.diag_indices(2 * K)] += ridge

            rhs = np.concatenate([-bx - lam * (L @ pu), -by - lam * (L @ pv)])

            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)

            if not np.all(np.isfinite(dp)):
                break

            du = np.clip(dp[:K], -0.9, 0.9)
            dv = np.clip(dp[K:], -0.9, 0.9)
            pu += du
            pv += dv

            if float(np.max(np.abs(du)) + np.max(np.abs(dv))) < 5e-4:
                break

    U = (Phi @ pu).reshape(n, n)
    V = (Phi @ pv).reshape(n, n)

    # Requested 10 x 10 block centred between pixels 63 and 64.
    lo = n // 2 - 5
    hi = n // 2 + 5
    u = float(U[lo:hi, lo:hi].mean())
    v = float(V[lo:hi, lo:hi].mean())

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 12.0 or abs(v) > 12.0:
        u, v = u_init, v_init
    return u, v
