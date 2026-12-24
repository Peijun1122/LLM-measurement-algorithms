import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    n = A.shape[0]

    # Camera-fixed background removal and spatial high-pass filtering.
    a = A - G
    b = B - G
    a = a - nd.gaussian_filter(a, 8.0)
    b = b - nd.gaussian_filter(b, 8.0)
    a = nd.gaussian_filter(a, 0.55)
    b = nd.gaussian_filter(b, 0.55)

    # Normalize brightness so the two frames contribute comparably.
    a = a / (np.sqrt(np.mean(a * a)) + 1e-12)
    b = b / (np.sqrt(np.mean(b * b)) + 1e-12)

    # Estimate particle density and adapt the final spatial support.
    med = np.median(a)
    noise = 1.4826 * np.median(np.abs(a - med)) + 1e-12
    sm = nd.gaussian_filter(a, 0.8)
    mx = nd.maximum_filter(sm, size=3, mode='nearest')
    count = np.count_nonzero((sm == mx) & (sm > 3.0 * noise))
    rho = count / float(n * n)
    rho = max(rho, 1e-4)
    sig = np.sqrt(25.0 / (2.0 * np.pi * rho))
    sig = float(np.clip(sig, 6.5, 22.0))

    Y, X = np.mgrid[0:n, 0:n].astype(float)
    center = (n - 1) * 0.5
    xc = X - center
    yc = Y - center

    # Coarse weighted cross-correlation for initialization.
    s_init = float(np.clip(1.2 * sig, 14.0, 24.0))
    win = np.exp(-(xc * xc + yc * yc) / (2.0 * s_init * s_init))
    aw = a * win
    bw0 = b * win
    aw = aw - aw.mean()
    bw0 = bw0 - bw0.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw0)).real
    )
    mid = n // 2
    R = 10
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    r0, c0 = np.unravel_index(np.argmax(S), S.shape)
    yy0 = mid - R + r0
    xx0 = mid - R + c0

    du = _p3(C[yy0, xx0 - 1], C[yy0, xx0], C[yy0, xx0 + 1])
    dv = _p3(C[yy0 - 1, xx0], C[yy0, xx0], C[yy0 + 1, xx0])
    u_init = float(xx0 - mid + du)
    v_init = float(yy0 - mid + dv)

    # Quadratic displacement model around the requested center.
    scale = 15.0
    x = xc / scale
    y = yc / scale
    basis = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)
    bf = basis.reshape(-1, 6)
    N = n * n

    # p[:6] = u coefficients, p[6:] = v coefficients.
    p = np.zeros(12, dtype=float)
    p[0] = u_init
    p[6] = v_init

    sigmas = [
        min(30.0, max(20.0, 1.60 * sig)),
        min(26.0, max(14.0, 1.25 * sig)),
        sig,
    ]
    blurs = [1.6, 0.65, 0.0]
    iterations = [5, 5, 6]

    for spatial_sigma, blur_sigma, niter in zip(sigmas, blurs, iterations):
        if blur_sigma > 0.0:
            aa = nd.gaussian_filter(a, blur_sigma)
            bb = nd.gaussian_filter(b, blur_sigma)
        else:
            aa = a
            bb = b

        bcoef = nd.spline_filter(bb, order=3, mode='nearest')
        w0 = np.exp(
            -(xc * xc + yc * yc) / (2.0 * spatial_sigma * spatial_sigma)
        ).ravel()

        for _ in range(niter):
            U = (bf @ p[:6]).reshape(n, n)
            V = (bf @ p[6:]).reshape(n, n)

            yy = Y + V
            xx = X + U
            bw = nd.map_coordinates(
                bcoef, [yy, xx], order=3, prefilter=False, mode='nearest'
            )

            gy, gx = np.gradient(bw)
            r = bw - aa
            rf = r.ravel()

            inside = (
                (xx >= 0.0) & (xx <= n - 1.0) &
                (yy >= 0.0) & (yy <= n - 1.0)
            ).ravel()
            wb = w0 * inside

            den = wb.sum() + 1e-12
            rms = np.sqrt(np.sum(wb * rf * rf) / den) + 1e-9
            cscale = 2.0 * rms

            # Cauchy IRLS weights reject unmatched particles and outliers.
            ww = wb / (1.0 + (rf / cscale) ** 2)

            gxf = gx.ravel()
            gyf = gy.ravel()
            J = np.empty((N, 12), dtype=float)
            J[:, :6] = bf * gxf[:, None]
            J[:, 6:] = bf * gyf[:, None]

            Jw = J * ww[:, None]
            H = Jw.T @ J
            rhs = Jw.T @ rf

            tr = np.trace(H)
            lam = 1e-4 * (tr / 12.0) + 1e-12
            H.flat[::13] += lam

            try:
                dp = np.linalg.solve(H, -rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -1.5, 1.5)
            dp[6] = np.clip(dp[6], -1.5, 1.5)
            for k in (1, 2, 7, 8):
                dp[k] = np.clip(dp[k], -1.0, 1.0)
            for k in (3, 4, 5, 9, 10, 11):
                dp[k] = np.clip(dp[k], -0.7, 0.7)

            p += dp
            if np.max(np.abs(dp)) < 5e-4:
                break

    # Average the quadratic field over the central 10 x 10 pixel square.
    # For pixels 59..68, mean((x-63.5)^2) = 8.25.
    qavg = 8.25 / (scale * scale)
    u_out = float(p[0] + (p[3] + p[5]) * qavg)
    v_out = float(p[6] + (p[9] + p[11]) * qavg)

    return u_out, v_out
