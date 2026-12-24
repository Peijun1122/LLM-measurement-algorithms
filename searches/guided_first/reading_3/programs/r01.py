import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    P = P - nd.gaussian_filter(P, 8.0)
    return P


def _down(P):
    return nd.gaussian_filter(P, 0.8, mode='nearest')[::2, ::2]


def _up(U, shape):
    n = shape[0]
    Y, X = np.mgrid[:n, :n]
    return 2.0 * nd.map_coordinates(U, [Y / 2.0, X / 2.0], order=1, mode='nearest')


def estimate(A, B, G):
    a0 = _prep(A, G)
    b0 = _prep(B, G)

    a_lev = [a0]
    b_lev = [b0]
    for _ in range(2):
        a_lev.append(_down(a_lev[-1]))
        b_lev.append(_down(b_lev[-1]))

    win_sigma = [5.0, 3.6, 2.4]
    iters = [6, 8, 12]
    clipv = [0.6, 0.7, 0.8]
    sm = [0.75, 0.65, 0.55]

    U = None
    V = None
    L = len(a_lev)

    for lev in range(L - 1, -1, -1):
        a = a_lev[lev]
        b = b_lev[lev]
        n = a.shape[0]

        if U is None:
            U = np.zeros((n, n), float)
            V = np.zeros((n, n), float)
        else:
            U = _up(U, (n, n))
            V = _up(V, (n, n))

        Y, X = np.mgrid[:n, :n].astype(float)
        sig = win_sigma[lev]

        for _ in range(iters[lev]):
            yy = Y + V
            xx = X + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')

            gy_a, gx_a = np.gradient(a)
            gy_b, gx_b = np.gradient(bw)
            gx = 0.5 * (gx_a + gx_b)
            gy = 0.5 * (gy_a + gy_b)

            r = bw - a
            med = np.median(r)
            sc = 1.4826 * np.median(np.abs(r - med)) + 1e-9
            w = 1.0 / (1.0 + (r / (4.0 * sc)) ** 2)

            Sxx = nd.gaussian_filter(w * gx * gx, sig, mode='nearest')
            Syy = nd.gaussian_filter(w * gy * gy, sig, mode='nearest')
            Sxy = nd.gaussian_filter(w * gx * gy, sig, mode='nearest')
            Bx = nd.gaussian_filter(w * gx * r, sig, mode='nearest')
            By = nd.gaussian_filter(w * gy * r, sig, mode='nearest')

            eps = 1.0e-2 * (Sxx + Syy) + 1e-8
            A11 = Sxx + eps
            A22 = Syy + eps
            det = A11 * A22 - Sxy * Sxy + 1e-15

            du = (-Bx * A22 + By * Sxy) / det
            dv = (Bx * Sxy - By * A11) / det

            cv = clipv[lev]
            du = np.clip(du, -cv, cv)
            dv = np.clip(dv, -cv, cv)

            du = nd.gaussian_filter(du, sm[lev], mode='nearest')
            dv = nd.gaussian_filter(dv, sm[lev], mode='nearest')

            U = U + du
            V = V + dv

    u = float(np.mean(U[59:69, 59:69]))
    v = float(np.mean(V[59:69, 59:69]))
    return u, v
