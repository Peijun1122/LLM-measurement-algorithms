import numpy as np
from scipy import ndimage as nd

_N = 96
_CENTRE = 43  # original pixels 59..68 after cropping 16 px from each side


def _pool(a):
    return 0.25 * (a[0::2, 0::2] + a[0::2, 1::2] +
                   a[1::2, 0::2] + a[1::2, 1::2])


def _parab(l, c, r):
    d = l - 2.0 * c + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial(f, m):
    n = f.shape[0]
    y, x = np.mgrid[:n, :n].astype(float)
    c = (n - 1) * 0.5
    w = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2.0 * 15.0 * 15.0))
    a = f * w
    b = m * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    mid = n // 2
    R = 9
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    jj = mid - R + j
    ii = mid - R + i
    dx = float(ii - mid)
    dy = float(jj - mid)
    if 1 <= ii < n - 1:
        dx += _parab(C[jj, ii - 1], C[jj, ii], C[jj, ii + 1])
    if 1 <= jj < n - 1:
        dy += _parab(C[jj - 1, ii], C[jj, ii], C[jj + 1, ii])
    return float(np.clip(dx, -9.0, 9.0)), float(np.clip(dy, -9.0, 9.0))


def _flow(f, m, u0, v0):
    f2 = _pool(f)
    m2 = _pool(m)
    f4 = _pool(f2[:, :])
    m4 = _pool(m2[:, :])
    # _pool on already pooled images still uses the 2x2 sub-samples correctly
    levels = (
        (f4, m4, 4.0, 30, 1.8, 0.55),
        (f2, m2, 2.0, 18, 1.2, 0.50),
        (f,  m,  1.0, 12, 0.8, 0.45),
    )
    u = None
    v = None
    for li, (fl, ml, scale, iters, sm, stepmax) in enumerate(levels):
        n = fl.shape[0]
        Y, X = np.mgrid[:n, :n].astype(float)
        if li == 0:
            u = np.full((n, n), u0 / 4.0, dtype=float)
            v = np.full((n, n), v0 / 4.0, dtype=float)
        else:
            u = nd.zoom(u, 2.0, order=1) * 2.0
            v = nd.zoom(v, 2.0, order=1) * 2.0
            if u.shape != fl.shape:
                u = u[:n, :n]
                v = v[:n, :n]
        lim = 10.0 / scale
        for _ in range(iters):
            yy = Y + v
            xx = X + u
            mw = nd.map_coordinates(ml, [yy, xx], order=3, mode='nearest')
            gy, gx = np.gradient(mw)
            diff = fl - mw
            den = gx * gx + gy * gy + (diff * diff) / 2.25 + 1e-4
            du = diff * gx / den
            dv = diff * gy / den
            inside = ((xx >= 0.0) & (xx <= n - 1.0) &
                      (yy >= 0.0) & (yy <= n - 1.0))
            du *= inside
            dv *= inside
            du = np.clip(du, -stepmax, stepmax)
            dv = np.clip(dv, -stepmax, stepmax)
            u = nd.gaussian_filter(u + du, sm, mode='nearest')
            v = nd.gaussian_filter(v + dv, sm, mode='nearest')
            u = np.clip(u, -lim, lim)
            v = np.clip(v, -lim, lim)
    return u, v


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    k = (A.shape[0] - _N) // 2
    Ra = (A - G)[k:k + _N, k:k + _N]
    Rb = (B - G)[k:k + _N, k:k + _N]

    # Particle-scale band-pass: removes residual background and isolates 2-3 px blobs.
    F = nd.gaussian_filter(Ra, 0.8) - nd.gaussian_filter(Ra, 3.0)
    M = nd.gaussian_filter(Rb, 0.8) - nd.gaussian_filter(Rb, 3.0)
    sc = np.sqrt(0.5 * (np.mean(F * F) + np.mean(M * M))) + 1e-9
    F /= sc
    M /= sc

    u0, v0 = _initial(F, M)
    uf, vf = _flow(F, M, u0, v0)
    ur, vr = _flow(M, F, -u0, -v0)

    # Reciprocal averaging makes the estimator exactly antisymmetric on image exchange.
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    box = slice(_CENTRE, _CENTRE + 10)
    return float(u[box, box].mean()), float(v[box, box].mean())
