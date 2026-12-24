import numpy as np
from scipy import ndimage as nd

CX = 63.5
CY = 63.5


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _background_free(I, G):
    I = np.asarray(I, float)
    G = np.asarray(G, float)
    D = I - G
    # Remove only a constant residual; gradients and particles are untouched.
    D = D - np.median(D)
    return D


def _initial_shift(DA, DB):
    n = DA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    sw = np.exp(-((X - CX) ** 2 + (Y - CY) ** 2) / (2.0 * 18.0 * 18.0))
    sw = np.sqrt(sw)
    a = DA * sw
    b = DB * sw
    a = a - a.mean()
    b = b - b.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    c = n // 2
    R = 10
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    iy = int(np.clip(iy, 1, 2 * R - 1))
    ix = int(np.clip(ix, 1, 2 * R - 1))
    gx = c - R + ix
    gy = c - R + iy
    sx = _p3(C[gy, gx - 1], C[gy, gx], C[gy, gx + 1])
    sy = _p3(C[gy - 1, gx], C[gy, gx], C[gy + 1, gx])
    return float(ix - R + sx), float(iy - R + sy)


def estimate(A, B, G):
    DA = _background_free(A, G)
    DB = _background_free(B, G)

    n = DA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)

    # Affine field about the centre, with coordinates normalised to 10 px.
    x = (X - CX) / 10.0
    y = (Y - CY) / 10.0

    u0, v0 = _initial_shift(DA, DB)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    # Narrow enough to follow shear but broad enough to contain particles.
    wsp = np.exp(-((X - CX) ** 2 + (Y - CY) ** 2) / (2.0 * 9.5 * 9.5))
    wsp_max = float(wsp.max())

    schedule = ((2.5, 5), (1.25, 5), (0.55, 5), (0.0, 6))

    for sg, nit in schedule:
        if sg > 0.0:
            a = nd.gaussian_filter(DA, sg, mode='nearest')
            b = nd.gaussian_filter(DB, sg, mode='nearest')
        else:
            a = DA
            b = DB

        # Cubic spline prefilters permit fast repeated sub-pixel warps.
        Sa = nd.spline_filter(a, order=3, mode='nearest')
        Sb = nd.spline_filter(b, order=3, mode='nearest')

        for it in range(nit):
            u = p[0] + p[1] * x + p[2] * y
            v = p[3] + p[4] * x + p[5] * y

            xa = X - 0.5 * u
            ya = Y - 0.5 * v
            xb = X + 0.5 * u
            yb = Y + 0.5 * v

            wa = nd.map_coordinates(
                Sa, [ya, xa], order=3, mode='nearest', prefilter=False
            )
            wb = nd.map_coordinates(
                Sb, [yb, xb], order=3, mode='nearest', prefilter=False
            )

            valid = (
                (xa >= 1.0) & (xa <= n - 2.0) &
                (ya >= 1.0) & (ya <= n - 2.0) &
                (xb >= 1.0) & (xb <= n - 2.0) &
                (yb >= 1.0) & (yb <= n - 2.0)
            )

            res = wb - wa

            gya, gxa = np.gradient(wa)
            gyb, gxb = np.gradient(wb)
            gx = 0.5 * (gxa + gxb)
            gy = 0.5 * (gya + gyb)

            # Exchange-symmetric robust scale and signal scale.
            ctr = valid & (wsp > 0.02 * wsp_max)
            if not np.any(ctr):
                sc = 1e-3
            else:
                rr = res[ctr]
                med = float(np.median(rr))
                mad = 1.4826 * float(np.median(np.abs(rr - med)))
                amp_img = 0.5 * (np.abs(wa[ctr]) + np.abs(wb[ctr]))
                amp = float(np.percentile(amp_img, 95.0))
                sc = max(mad, 0.08 * amp, 1e-5)

            denom = 2.5 * sc
            wr = 1.0 / (1.0 + (res / denom) ** 2)
            w = wsp * valid.astype(float) * wr
            ws = float(w.sum())
            if ws < 1e-12:
                break

            # Jacobian rows for affine displacement update.
            M = np.stack(
                [gx, gx * x, gx * y, gy, gy * x, gy * y], axis=-1
            ).reshape(-1, 6)
            wf = w.ravel()
            rf = res.ravel()

            H = M.T @ (M * wf[:, None])
            rhs = M.T @ (wf * rf)
            tr = float(np.trace(H)) + 1e-12
            H = H + np.diag(
                [
                    1e-9 * tr,
                    4e-4 * tr,
                    4e-4 * tr,
                    1e-9 * tr,
                    4e-4 * tr,
                    4e-4 * tr,
                ]
            )
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break

            # Sign-symmetric clipping keeps A/B exchange behaviour intact.
            dp[0] = np.clip(dp[0], -1.5, 1.5)
            dp[3] = np.clip(dp[3], -1.5, 1.5)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.6, 0.6)
            p = p + dp

            if it >= 1 and abs(dp[0]) + abs(dp[3]) < 2e-3:
                break

    return float(p[0]), float(p[3])
