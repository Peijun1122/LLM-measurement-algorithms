import numpy as np
from scipy import ndimage as nd


def _parabola(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _particle_weight(F, G):
    d = F - G
    fine = nd.gaussian_filter(d, 0.65, mode='nearest')
    broad = nd.gaussian_filter(d, 2.30, mode='nearest')
    h = fine - broad
    med = float(np.median(h))
    mad = 1.4826 * float(np.median(np.abs(h - med))) + 1e-9
    z = (h - med) / mad
    pos = np.clip(z - 1.15, 0.0, 8.0)
    e = nd.gaussian_filter(pos, 1.05, mode='nearest')
    p = np.clip(e / 1.25, 0.0, 1.0)
    return p.astype(float)


def _init_shift(a, b, wa, wb):
    n = a.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    s = 8.5
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * s * s))
    floor = 0.18
    ka = floor + (1.0 - floor) * wa
    kb = floor + (1.0 - floor) * wb
    aw = (a - float(a.mean())) * w * ka
    bw = (b - float(b.mean())) * kb
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real
    )
    mid = n // 2
    R = 10
    sub = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _parabola(sub[j, i - 1], sub[j, i], sub[j, i + 1])
    v = (j - R) + _parabola(sub[j - 1, i], sub[j, i], sub[j + 1, i])
    return float(u), float(v)


def _lk_quad(a0, b0, wa0, wb0):
    n = a0.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    dx = X - c
    dy = Y - c
    Xf = X.ravel()
    Yf = Y.ravel()
    xs = (dx / 10.0).ravel()
    ys = (dy / 10.0).ravel()
    N = n * n

    Bmat = np.column_stack((
        np.ones(N), xs, ys, xs * xs, xs * ys, ys * ys
    ))

    u0, v0 = _init_shift(a0, b0, wa0, wb0)
    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    stages = ((1.5, 5, 7.5), (0.9, 5, 8.5), (0.0, 6, 9.0))
    reg_diag = np.array(
        [1.0, 1.0, 1.0, 3.0, 3.0, 3.0,
         1.0, 1.0, 1.0, 3.0, 3.0, 3.0], dtype=float
    )
    r2 = ((X - c) ** 2 + (Y - c) ** 2).ravel()
    wa = np.clip(wa0.ravel(), 0.0, 1.0)
    wb_raw = np.clip(wb0, 0.0, 1.0)
    floor = 0.12

    for sigma, iterations, sigma_w in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(a0, sigma, mode='nearest')
            b = nd.gaussian_filter(b0, sigma, mode='nearest')
        else:
            a = a0
            b = b0

        bspline = nd.spline_filter(b, order=3, mode='nearest')
        ay, ax = np.gradient(a)
        axf = ax.ravel()
        ayf = ay.ravel()
        af = a.ravel()

        w0 = np.exp(-r2 / (2.0 * sigma_w * sigma_w))

        for _ in range(iterations):
            u = Bmat @ p[:6]
            v = Bmat @ p[6:]
            xx = Xf + u
            yy = Yf + v

            inside = (
                (xx >= 0.0) & (xx <= n - 1.0) &
                (yy >= 0.0) & (yy <= n - 1.0)
            )

            bw = nd.map_coordinates(
                bspline, [yy, xx], order=3, prefilter=False, mode='nearest'
            )
            res = bw - af

            bw2 = bw.reshape(n, n)
            by, bx = np.gradient(bw2)
            gx = 0.5 * (axf + bx.ravel())
            gy = 0.5 * (ayf + by.ravel())

            wbw = nd.map_coordinates(
                wb_raw, [yy, xx], order=1, prefilter=False, mode='nearest'
            ).ravel()
            feature_w = 0.5 * (wa + wbw)
            kernel_w = floor + (1.0 - floor) * np.clip(feature_w, 0.0, 1.0)

            active = w0 * inside * kernel_w
            denom = float(active.sum()) + 1e-12
            sc = np.sqrt(float((active * res * res).sum()) / denom) + 1e-9
            w = active / (1.0 + (res / (2.0 * sc)) ** 2)

            J = np.empty((N, 12), dtype=float)
            J[:, :6] = gx[:, None] * Bmat
            J[:, 6:] = gy[:, None] * Bmat

            Jw = J * w[:, None]
            H = J.T @ Jw
            g = Jw.T @ res

            tr = float(np.trace(H)) + 1e-12
            H += np.diag(1e-4 * tr * reg_diag)
            H += np.eye(12) * 1e-8

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, g, rcond=None)[0]

            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[6] = np.clip(dp[6], -1.0, 1.0)
            for k in (1, 2, 7, 8):
                dp[k] = np.clip(dp[k], -0.5, 0.5)
            for k in (3, 4, 5, 9, 10, 11):
                dp[k] = np.clip(dp[k], -0.25, 0.25)

            p += dp
            p[0] = np.clip(p[0], -12.0, 12.0)
            p[6] = np.clip(p[6], -12.0, 12.0)

            if abs(dp[0]) + abs(dp[6]) < 1e-3 and float(np.linalg.norm(dp)) < 0.02:
                break

    return p


def _eval_quad(p, X, Y):
    n = p.size
    if n == 12:
        c = 31.5
    else:
        c = 31.5
    x = (X - c) / 10.0
    y = (Y - c) / 10.0
    u = p[0] + p[1] * x + p[2] * y + p[3] * x * x + p[4] * x * y + p[5] * y * y
    v = p[6] + p[7] * x + p[8] * y + p[9] * x * x + p[10] * x * y + p[11] * y * y
    return u, v


def _symmetric_midpoint_mean(pf, pb):
    # Particles whose trajectory midpoint lies in the central 10x10 block.
    # The implicit midpoint map is symmetric under exchanging A and B:
    #   d = 0.5 * (u_forward(m - d/2) - u_backward(m + d/2)).
    grid = np.arange(27.0, 37.0)  # local coordinates for global 59..68
    MX, MY = np.meshgrid(grid, grid)
    X = MX.ravel()
    Y = MY.ravel()

    uf0, vf0 = _eval_quad(pf, X, Y)
    ub0, vb0 = _eval_quad(pb, X, Y)
    dU = 0.5 * (uf0 - ub0)
    dV = 0.5 * (vf0 - vb0)

    for _ in range(5):
        uf, vf = _eval_quad(pf, X - 0.5 * dU, Y - 0.5 * dV)
        ub, vb = _eval_quad(pb, X + 0.5 * dU, Y + 0.5 * dV)
        nU = 0.5 * (uf - ub)
        nV = 0.5 * (vf - vb)
        dU = 0.5 * (dU + nU)
        dV = 0.5 * (dV + nV)

    return float(np.mean(dU)), float(np.mean(dV))


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    n = 64
    k = (A.shape[0] - n) // 2
    sl = slice(k, k + n)
    a_raw = A[sl, sl]
    b_raw = B[sl, sl]
    g = G[sl, sl]

    wa = _particle_weight(a_raw, g)
    wb = _particle_weight(b_raw, g)

    # Keep the full moving-particle signal, but strongly suppress the static
    # camera-side scene in the registration itself.  The soft particle maps
    # still supply most of the weight, so sparse foregrounds remain stable.
    beta = 0.80
    a = a_raw - beta * g
    b = b_raw - beta * g

    pf = _lk_quad(a, b, wa, wb)
    pb = _lk_quad(b, a, wb, wa)

    u, v = _symmetric_midpoint_mean(pf, pb)
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))
