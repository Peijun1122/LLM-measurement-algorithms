import numpy as np
from scipy import ndimage as nd

# Dense, symmetric, background-subtracted registration with a smooth quadratic
# displacement field.  The two images are warped to their midpoint, so swapping
# A and B reverses the displacement exactly.  Robust IRLS downweights particles
# that enter or leave the light sheet, and a centre-weighted region lets the
# quadratic field absorb shear/curvature while the answer is evaluated as the
# mean over the central 10x10 pixels.
_N = 96
_START = 16
_C = 47.5                    # centre of the 96x96 crop (global 63.5)
_Q = 8.25 / 400.0            # mean of (dx/20)^2 over the central 10 pixels


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _prep(X, G):
    k = _START
    r = np.asarray(X, float)[k:k + _N, k:k + _N] - \
        np.asarray(G, float)[k:k + _N, k:k + _N]
    f = nd.gaussian_filter(r, 0.75) - nd.gaussian_filter(r, 2.8)
    return f


def _corr_peak(a, b):
    n = a.shape[0]
    y, x = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((x - _C) ** 2 + (y - _C) ** 2) / (2.0 * 25.0 ** 2))
    aa = (a - a.mean()) * w
    bb = (b - b.mean()) * w
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    mid = n // 2
    R = 10
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = min(max(j, 1), 2 * R - 1)
    i = min(max(i, 1), 2 * R - 1)
    rr, cc = mid - R + j, mid - R + i
    u = float(cc - mid)
    v = float(rr - mid)
    if 1 <= cc < n - 1:
        u += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        v += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def _basis(X, Y):
    return np.stack([np.ones_like(X), X, Y, X * X, Y * Y, X * Y],
                    axis=-1)


def estimate(A, B, G):
    FA = _prep(A, G)
    FB = _prep(B, G)
    sc0 = np.sqrt(0.5 * (np.mean(FA * FA) + np.mean(FB * FB))) + 1e-12
    FA /= sc0
    FB /= sc0

    # Symmetric initial translation.
    u1, v1 = _corr_peak(FA, FB)
    u2, v2 = _corr_peak(FB, FA)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)

    # p[:6] = u polynomial coefficients, p[6:] = v polynomial coefficients
    p = np.zeros(12, float)
    p[0] = u
    p[6] = v

    Y0, X0 = np.mgrid[: _N, : _N].astype(float)
    dx0 = X0 - _C
    dy0 = Y0 - _C
    r2 = dx0 * dx0 + dy0 * dy0
    w0 = np.exp(-r2 / (2.0 * 21.0 * 21.0))
    Xn = dx0 / 20.0
    Yn = dy0 / 20.0
    Bm = _basis(Xn, Yn)

    # Clip limits per parameter (centre, linear, quadratic).
    clim = np.array([1.5, 0.45, 0.45, 0.20, 0.20, 0.20], float)
    clim = np.concatenate([clim, clim])

    for sg, iters in ((1.6, 6), (0.75, 5), (0.0, 5)):
        if sg > 0.0:
            a = nd.gaussian_filter(FA, sg)
            b = nd.gaussian_filter(FB, sg)
        else:
            a = FA
            b = FB

        for _ in range(iters):
            U = Bm @ p[:6]
            V = Bm @ p[6:]
            ya, xa = Y0 - 0.5 * V, X0 - 0.5 * U
            yb, xb = Y0 + 0.5 * V, X0 + 0.5 * U
            am = nd.map_coordinates(a, [ya, xa], order=3, mode='nearest')
            bm = nd.map_coordinates(b, [yb, xb], order=3, mode='nearest')

            inside = ((xa >= 0.0) & (xa <= _N - 1.0) &
                      (ya >= 0.0) & (ya <= _N - 1.0) &
                      (xb >= 0.0) & (xb <= _N - 1.0) &
                      (yb >= 0.0) & (yb <= _N - 1.0))
            wb = w0 * inside
            sw = wb.sum()
            if sw < 1e-9:
                break

            r = bm - am
            sc = np.sqrt((wb * r * r).sum() / sw) + 1e-9
            wr = 1.0 / (1.0 + (r / (2.5 * sc)) ** 2)
            w = wb * wr

            gay, gax = np.gradient(am)
            gby, gbx = np.gradient(bm)
            gx = 0.5 * (gax + gbx)
            gy = 0.5 * (gay + gby)

            # Jacobian columns for the 12 polynomial parameters.
            # u-part uses gx, v-part uses gy.
            J = np.empty((_N * _N, 12), float)
            Bf = Bm.reshape(-1, 6)
            J[:, :6] = (gx.reshape(-1, 1) * Bf)
            J[:, 6:] = (gy.reshape(-1, 1) * Bf)

            wf = w.ravel()
            rf = r.ravel()
            H = J.T @ (J * wf[:, None])
            g = J.T @ (wf * rf)

            tr = np.trace(H) + 1e-12
            reg = np.array([1e-7, 1e-5, 1e-5, 1e-3, 1e-3, 1e-3], float)
            reg = np.concatenate([reg, reg]) * tr
            H += np.diag(reg + 1e-10)

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, g, rcond=None)[0]

            # Separate clipping for u and v parameter blocks.
            dp = np.clip(dp, -clim, clim)
            p += dp
            if np.max(np.abs(dp)) < 2e-4:
                break

    u_mean = p[0] + _Q * (p[3] + p[4])
    v_mean = p[6] + _Q * (p[9] + p[10])
    return float(u_mean), float(v_mean)
