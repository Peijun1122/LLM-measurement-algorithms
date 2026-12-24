import numpy as np
from scipy import ndimage as nd


def _phase_shift(a, b):
    n = a.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    fa = np.fft.fft2(a * w)
    fb = np.fft.fft2(b * w)
    c = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)
    c0 = n // 2
    R = 10
    s = c[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(np.argmax(s), s.shape)
    j += c0 - R
    i += c0 - R

    def par(l, m, r):
        d = l - 2.0 * m + r
        if d >= -1e-12:
            return 0.0
        return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))

    dx = i - c0
    dy = j - c0
    if 0 < i < n - 1:
        dx += par(c[j, i - 1], c[j, i], c[j, i + 1])
    if 0 < j < n - 1:
        dy += par(c[j - 1, i], c[j, i], c[j + 1, i])
    return float(dx), float(dy)


def _prep(x, g, sig):
    z = x - g
    z = z - nd.gaussian_filter(z, 6.0)
    z = np.sign(z) * np.maximum(np.abs(z) - 1.0 * sig, 0.0)
    return z.astype(float)


def _avg(f):
    g = np.empty_like(f)
    g[1:-1, 1:-1] = 0.25 * (
        f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]
    )
    g[0, :] = f[0, :]
    g[-1, :] = f[-1, :]
    g[:, 0] = f[:, 0]
    g[:, -1] = f[:, -1]
    return g


def _up(f, shape):
    ny, nx = shape
    oy, ox = f.shape
    fy = ny / float(oy)
    fx = nx / float(ox)
    Y, X = np.mgrid[:ny, :nx].astype(float)
    return nd.map_coordinates(f, [Y / fy, X / fx], order=1, mode='nearest') * fy


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    za = A - G
    zb = B - G
    za = za - nd.gaussian_filter(za, 6.0)
    zb = zb - nd.gaussian_filter(zb, 6.0)
    med = np.median(np.abs(np.concatenate([za.ravel(), zb.ravel()])))
    sig = 1.4826 * med + 1e-9
    XA = np.sign(za) * np.maximum(np.abs(za) - 0.8 * sig, 0.0)
    XB = np.sign(zb) * np.maximum(np.abs(zb) - 0.8 * sig, 0.0)

    u_c, v_c = _phase_shift(XA, XB)

    pa = [XA]
    pb = [XB]
    while pa[-1].shape[0] > 16:
        pa.append(nd.gaussian_filter(pa[-1], 0.7)[::2, ::2])
        pb.append(nd.gaussian_filter(pb[-1], 0.7)[::2, ::2])

    u = None
    v = None
    outer_counts = [4, 3, 3, 3]
    inner_count = 7
    L_pix = [2.2, 2.2, 2.6, 4.5]

    for lev in range(len(pa) - 1, -1, -1):
        a = pa[lev]
        b = pb[lev]
        ny, nx = a.shape
        factor = 128.0 / ny

        if u is None:
            u = np.full((ny, nx), u_c / factor, dtype=float)
            v = np.full((ny, nx), v_c / factor, dtype=float)
        else:
            u = _up(u, (ny, nx))
            v = _up(v, (ny, nx))

        Y, X = np.mgrid[:ny, :nx].astype(float)
        interp_order = 3 if ny >= 64 else 1
        L = L_pix[lev]

        for out in range(outer_counts[lev]):
            Bw = nd.map_coordinates(
                b, [Y + v, X + u], order=interp_order, mode='nearest'
            )
            gy, gx = np.gradient(Bw)
            r = Bw - a

            amp = max(
                float(np.percentile(a, 99.0)),
                float(np.percentile(b, 99.0)),
                1e-9,
            )
            c = 3.0 * amp
            q = 1.0 / (1.0 + (r / c) ** 2)

            g2 = float(np.percentile(q * (gx * gx + gy * gy), 98.0))
            g2 = max(g2, 1e-6 * amp * amp, 1e-12)
            beta = 4.0 * L * L * g2

            du = np.zeros_like(u)
            dv = np.zeros_like(v)

            for _ in range(inner_count):
                ub = _avg(du)
                vb = _avg(dv)
                a11 = beta + q * gx * gx
                a12 = q * gx * gy
                a22 = beta + q * gy * gy
                ru = beta * ub - q * gx * r
                rv = beta * vb - q * gy * r
                det = a11 * a22 - a12 * a12 + 1e-30
                ndu = (ru * a22 - a12 * rv) / det
                ndv = (a11 * rv - a12 * ru) / det
                ndu = np.clip(ndu, -1.5, 1.5)
                ndv = np.clip(ndv, -1.5, 1.5)
                du = 0.8 * ndu + 0.2 * du
                dv = 0.8 * ndv + 0.2 * dv

            u = u + du
            v = v + dv

    c0 = 63
    uc = float(np.nanmean(u[c0 - 4:c0 + 6, c0 - 4:c0 + 6]))
    vc = float(np.nanmean(v[c0 - 4:c0 + 6, c0 - 4:c0 + 6]))

    if not np.isfinite(uc) or not np.isfinite(vc):
        uc, vc = u_c, v_c
    return float(np.clip(uc, -12.0, 12.0)), float(np.clip(vc, -12.0, 12.0))
