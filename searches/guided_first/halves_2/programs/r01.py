import numpy as np
from scipy import ndimage as nd


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Isolate moving tracers from the fixed camera-side background.
    a = A - G
    b = B - G
    a -= np.median(a)
    b -= np.median(b)

    ab = np.concatenate([a.ravel(), b.ravel()])
    scale = 1.4826 * np.median(np.abs(ab - np.median(ab)))
    if scale < 1e-8:
        scale = np.std(ab) + 1e-8
    a /= scale
    b /= scale
    a = np.clip(a, -20.0, 20.0)
    b = np.clip(b, -20.0, 20.0)

    # Four-level Gaussian pyramid: 128 -> 64 -> 32 -> 16.
    pa, pb = [a], [b]
    for _ in range(3):
        pa.append(nd.gaussian_filter(pa[-1], 0.8)[::2, ::2])
        pb.append(nd.gaussian_filter(pb[-1], 0.8)[::2, ::2])

    u = None
    v = None
    lam = 0.25

    for lev in range(3, -1, -1):
        Al = pa[lev]
        Bl = pb[lev]
        n = Al.shape[0]

        if u is None:
            u = np.zeros((n, n), dtype=float)
            v = np.zeros((n, n), dtype=float)
        else:
            old_n = u.shape[0]
            f = float(n) / float(old_n)
            u = nd.zoom(u, f, order=1) * f
            v = nd.zoom(v, f, order=1) * f
            if u.shape != (n, n):
                u = u[:n, :n]
                v = v[:n, :n]

        Y, X = np.mgrid[:n, :n].astype(float)
        lim = 12.0 * n / 128.0 + 1.0

        for _ in range(3):
            yy = Y + v
            xx = X + u
            Bw = nd.map_coordinates(Bl, [yy, xx], order=1, mode='nearest')
            gy, gx = np.gradient(Bw)

            r = Bw - Al
            r -= np.median(r)
            sr = 1.4826 * np.median(np.abs(r)) + 0.05
            w = 1.0 / (1.0 + (r / (2.0 * sr)) ** 2)

            du = np.zeros((n, n), dtype=float)
            dv = np.zeros((n, n), dtype=float)

            for _ in range(7):
                pu = np.pad(du, 1, mode='edge')
                pv = np.pad(dv, 1, mode='edge')
                ubar = 0.25 * (
                    pu[1:-1, :-2] + pu[1:-1, 2:] +
                    pu[:-2, 1:-1] + pu[2:, 1:-1]
                )
                vbar = 0.25 * (
                    pv[1:-1, :-2] + pv[1:-1, 2:] +
                    pv[:-2, 1:-1] + pv[2:, 1:-1]
                )

                a11 = w * gx * gx + lam
                a12 = w * gx * gy
                a22 = w * gy * gy + lam
                rhs1 = lam * ubar - w * gx * r
                rhs2 = lam * vbar - w * gy * r

                det = a11 * a22 - a12 * a12 + 1e-12
                du = (rhs1 * a22 - a12 * rhs2) / det
                dv = (a11 * rhs2 - a12 * rhs1) / det

            du = np.clip(du, -1.0, 1.0)
            dv = np.clip(dv, -1.0, 1.0)
            u = np.clip(u + du, -lim, lim)
            v = np.clip(v + dv, -lim, lim)

    # Central 10 x 10 pixels, centred between pixels 63 and 64.
    uc = float(np.mean(u[59:69, 59:69]))
    vc = float(np.mean(v[59:69, 59:69]))
    return uc, vc
