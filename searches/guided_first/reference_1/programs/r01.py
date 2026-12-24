import numpy as np
from scipy import ndimage as nd


def _initial_shift(a, b):
    n = a.shape[0]
    y, x = np.mgrid[:n, :n].astype(float)
    # centre-weighted correlation initialization
    w = np.exp(-(((x - (n - 1) / 2.0) ** 2 + (y - (n - 1) / 2.0) ** 2) /
                 (2.0 * 23.0 * 23.0)))
    a = np.maximum(a, 0.0) * w
    b = np.maximum(b, 0.0) * w
    a -= a.mean()
    b -= b.mean()
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) *
                                      np.fft.fft2(b)).real)
    c0 = n // 2
    R = 12
    S = c[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    jj = int(np.clip(jj, 1, 2 * R - 1))
    ii = int(np.clip(ii, 1, 2 * R - 1))

    def parab(l, m, r):
        d = l - 2.0 * m + r
        if d >= -1e-12:
            return 0.0
        return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))

    u = ii - R + parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    v = jj - R + parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    return u, v


def _level(a, b, u, v, iters, order, step_max, alpha_frac):
    ny, nx = a.shape
    Y, X = np.mgrid[:ny, :nx].astype(float)
    limit = 12.0 * ny / 128.0

    for _ in range(iters):
        coords = [Y + v, X + u]
        bw = nd.map_coordinates(b, coords, order=order, mode='nearest')
        gy, gx = np.gradient(bw)
        r = bw - a

        # gentle robust weighting: entries/leavings and outliers lose influence
        wgt = 1.0 / np.sqrt(1.0 + (r / 3.0) ** 2)

        e = float(np.mean(gx * gx + gy * gy)) + 1e-9
        alpha = alpha_frac * e

        # neighbours' average displacement (smoothness on the total field)
        us = nd.uniform_filter(u, size=3, mode='nearest')
        vs = nd.uniform_filter(v, size=3, mode='nearest')
        ubar = (9.0 * us - u) / 8.0
        vbar = (9.0 * vs - v) / 8.0

        a11 = wgt * gx * gx + alpha
        a12 = wgt * gx * gy
        a22 = wgt * gy * gy + alpha
        rhs1 = -wgt * gx * r + alpha * (ubar - u)
        rhs2 = -wgt * gy * r + alpha * (vbar - v)

        det = a11 * a22 - a12 * a12
        det = np.where(np.abs(det) < 1e-15, 1e-15, det)
        du = (a22 * rhs1 - a12 * rhs2) / det
        dv = (a11 * rhs2 - a12 * rhs1) / det

        du = np.clip(du, -step_max, step_max)
        dv = np.clip(dv, -step_max, step_max)
        u = np.clip(u + du, -limit, limit)
        v = np.clip(v + dv, -limit, limit)

    return u, v


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    # Remove the static camera-side background
    a0 = A - G
    b0 = B - G
    a0 -= np.median(a0)
    b0 -= np.median(b0)

    # Robust common scaling of the noise floor
    ma = np.median(np.abs(a0)) + 1e-9
    mb = np.median(np.abs(b0)) + 1e-9
    sc = 0.5 * (ma + mb)
    sc = max(sc, 1e-6)
    a0 = a0 / sc
    b0 = b0 / sc

    # Mild denoising; tracer particles are 2-3 pixels wide.
    a_full = nd.gaussian_filter(a0, 0.75, mode='nearest')
    b_full = nd.gaussian_filter(b0, 0.75, mode='nearest')

    u0, v0 = _initial_shift(a_full, b_full)

    # Build only three levels: 32, 64, 128. Starting too coarse destroys particles.
    a64 = nd.gaussian_filter(a_full, 0.8, mode='nearest')[::2, ::2]
    b64 = nd.gaussian_filter(b_full, 0.8, mode='nearest')[::2, ::2]
    a32 = nd.gaussian_filter(a64, 0.8, mode='nearest')[::2, ::2]
    b32 = nd.gaussian_filter(b64, 0.8, mode='nearest')[::2, ::2]

    # Initial displacement is in full-resolution pixels -> level-32 pixels
    u = np.full_like(a32, u0 / 4.0, dtype=float)
    v = np.full_like(a32, v0 / 4.0, dtype=float)

    u, v = _level(a32, b32, u, v, iters=14, order=1,
                  step_max=0.65, alpha_frac=0.28)

    # 32 -> 64: shrink vector field by interpolation, double pixel units
    u = nd.zoom(u, 2.0, order=1) * 2.0
    v = nd.zoom(v, 2.0, order=1) * 2.0
    u, v = _level(a64, b64, u, v, iters=10, order=1,
                  step_max=0.55, alpha_frac=0.24)

    # 64 -> 128
    u = nd.zoom(u, 2.0, order=1) * 2.0
    v = nd.zoom(v, 2.0, order=1) * 2.0
    u, v = _level(a_full, b_full, u, v, iters=10, order=3,
                  step_max=0.45, alpha_frac=0.20)

    # Mean displacement over the central 10 x 10 pixels, symmetric about 63.5
    uc = float(np.mean(u[59:69, 59:69]))
    vc = float(np.mean(v[59:69, 59:69]))
    return uc, vc
