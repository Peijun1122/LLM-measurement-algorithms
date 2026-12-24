import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial(C, D):
    n = C.shape[0]
    y, x = np.mgrid[:n, :n].astype(float)
    c0 = (n - 1) / 2.0
    sig = 13.0
    w = np.exp(-((x - c0) ** 2 + (y - c0) ** 2) / (2.0 * sig * sig))

    a = (C - C.mean()) * w
    b = D - D.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )

    R = 8
    mid = n // 2
    S = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)

    # keep the peak interior so the three-point fit is defined
    iy = min(max(iy, 1), 2 * R - 1)
    ix = min(max(ix, 1), 2 * R - 1)

    sx = _p3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1])
    sy = _p3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix])

    u = (ix - R) + sx
    v = (iy - R) + sy
    return float(u), float(v)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Remove the fixed camera background.  Only positive residuals are particles.
    C0 = A - G
    D0 = B - G
    C0 -= np.median(C0)
    D0 -= np.median(D0)
    C0 = np.maximum(C0, 0.0)
    D0 = np.maximum(D0, 0.0)

    u_init, v_init = _initial(C0, D0)

    inv_two_pi = 1.0 / (2.0 * np.pi)
    u = None
    v = None

    # factors are downsampling factors; flow is always stored in full pixels
    levels = ((4, 2.0, 4), (2, 3.0, 4), (1, 4.5, 5))

    for factor, win_sigma, iters in levels:
        if factor > 1:
            sm = 0.5 * factor
            C = nd.gaussian_filter(C0, sm, mode="nearest")[::factor, ::factor]
            D = nd.gaussian_filter(D0, sm, mode="nearest")[::factor, ::factor]
        else:
            C = C0
            D = D0

        ny, nx = C.shape
        if u is None:
            u = np.full((ny, nx), u_init, dtype=float)
            v = np.full((ny, nx), v_init, dtype=float)
        else:
            zy = ny / float(u.shape[0])
            zx = nx / float(u.shape[1])
            u = nd.zoom(u, (zy, zx), order=1, mode="nearest")
            v = nd.zoom(v, (zy, zx), order=1, mode="nearest")

        Y, X = np.mgrid[:ny, :nx].astype(float)

        for _ in range(iters):
            # Warp B toward A.  u is horizontal/column displacement.
            sampled = nd.map_coordinates(
                D,
                [Y + v / factor, X + u / factor],
                order=1,
                mode="nearest",
            )

            gy, gx = np.gradient(sampled)
            r = sampled - C

            # Cauchy reweighting: particles that leave or enter are downweighted.
            q = np.percentile(np.abs(r), 99.0)
            s = max(0.5 * q, 1e-6)
            rw = 1.0 / (1.0 + (r / s) ** 2)

            Gxx = nd.gaussian_filter(rw * gx * gx, win_sigma, mode="nearest")
            Gxy = nd.gaussian_filter(rw * gx * gy, win_sigma, mode="nearest")
            Gyy = nd.gaussian_filter(rw * gy * gy, win_sigma, mode="nearest")
            bx = nd.gaussian_filter(rw * gx * r, win_sigma, mode="nearest")
            by = nd.gaussian_filter(rw * gy * r, win_sigma, mode="nearest")

            tr = Gxx + Gyy
            lam = 1e-3 * tr + 1e-6
            Hxx = Gxx + lam
            Hyy = Gyy + lam
            det = Hxx * Hyy - Gxy * Gxy
            det = np.maximum(det, 1e-12)

            du = -(Hyy * bx - Gxy * by) / det
            dv = -(-Gxy * bx + Hxx * by) / det

            max_step = 1.5
            du = np.clip(du, -max_step, max_step)
            dv = np.clip(dv, -max_step, max_step)

            u += du * factor
            v += dv * factor

            # A little propagation through weakly textured gaps.
            u = nd.gaussian_filter(u, 0.65, mode="nearest")
            v = nd.gaussian_filter(v, 0.65, mode="nearest")

    # Mean over the central 10 x 10 pixels (centre at 63.5, 63.5).
    return float(u[59:69, 59:69].mean()), float(v[59:69, 59:69].mean())
