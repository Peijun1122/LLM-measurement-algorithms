import numpy as np
from scipy import ndimage as nd


def _feature_pair(A, B, G):
    def raw(F):
        fg = F - G
        s = (nd.gaussian_filter(fg, 0.65, mode='nearest') -
             nd.gaussian_filter(fg, 2.6, mode='nearest'))
        med = float(np.median(s))
        mad = 1.4826 * float(np.median(np.abs(s - med))) + 1e-9
        return s, med, mad

    sa, ma, da = raw(A)
    sb, mb, db = raw(B)

    def pos(s, med, mad):
        f = np.maximum(s - med - 0.35 * mad, 0.0)
        v = f[f > 0.0]
        if v.size > 20:
            q = float(np.percentile(v, 96.0))
        else:
            q = float(v.max()) if v.size else 0.0
        if q <= 1e-9:
            return np.zeros_like(f)
        return np.clip(f / q, 0.0, 4.0)

    return pos(sa, ma, da), pos(sb, mb, db)


def _pyramid(f):
    out = [f]
    cur = f
    for _ in range(3):
        cur = nd.gaussian_filter(cur, 1.0, mode='nearest')[::2, ::2]
        out.append(cur)
    return out


def _up2(z):
    n, m = z.shape
    yy, xx = np.mgrid[:2 * n, :2 * m].astype(float) * 0.5
    return nd.map_coordinates(z, [yy, xx], order=1, mode='nearest')


def _dense_flow(PA, PB):
    # Levels: 0=128, 1=64, 2=32, 3=16.
    its = (2, 3, 4, 4)
    sig = (3.2, 3.0, 2.4, 1.8)

    u = None
    v = None

    for lev in (3, 2, 1, 0):
        A = PA[lev]
        B = PB[lev]
        n = A.shape[0]

        if u is None:
            u = np.zeros((n, n), dtype=float)
            v = np.zeros((n, n), dtype=float)
        else:
            u = _up2(u) * 2.0
            v = _up2(v) * 2.0

        Y, X = np.mgrid[:n, :n].astype(float)
        ay, ax = np.gradient(A)

        cubic = lev <= 1
        if cubic:
            Bs = nd.spline_filter(B, order=3, mode='nearest')
        else:
            Bs = B

        s = sig[lev]
        for _ in range(its[lev]):
            xx = X + u
            yy = Y + v

            if cubic:
                bw = nd.map_coordinates(
                    Bs, [yy, xx], order=3, prefilter=False, mode='nearest'
                )
            else:
                bw = nd.map_coordinates(
                    Bs, [yy, xx], order=1, prefilter=False, mode='nearest'
                )

            inside = ((xx >= 0.0) & (xx <= n - 1.0) &
                      (yy >= 0.0) & (yy <= n - 1.0))
            res = bw - A

            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)

            # Cauchy downweighting of entering/leaving particles and noise.
            w = inside / (1.0 + (res / 1.5) ** 2)

            stack = np.stack((
                w * gx * gx,
                w * gx * gy,
                w * gy * gy,
                w * gx * res,
                w * gy * res,
            ), axis=0)
            T = nd.gaussian_filter(
                stack, sigma=(0.0, s, s), mode='nearest', truncate=3.0
            )

            gxx, gxy, gyy, gxt, gyt = T
            reg = 0.01 * float(np.mean(gxx + gyy)) + 1e-3
            a = gxx + reg
            c = gyy + reg
            det = a * c - gxy * gxy
            ok = det > 1e-12

            du = np.zeros_like(a)
            dv = np.zeros_like(a)
            du[ok] = -(c[ok] * gxt[ok] - gxy[ok] * gyt[ok]) / det[ok]
            dv[ok] = -(-gxy[ok] * gxt[ok] + a[ok] * gyt[ok]) / det[ok]

            lim = 0.9 if lev <= 1 else 1.1
            du = np.clip(du, -lim, lim)
            dv = np.clip(dv, -lim, lim)

            u += du
            v += dv

        # Mild spatial regularization also carries updates into empty gaps.
        sm = 0.5 if lev == 0 else 0.8
        u = nd.gaussian_filter(u, sm, mode='nearest')
        v = nd.gaussian_filter(v, sm, mode='nearest')

    return u, v


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    fa, fb = _feature_pair(A, B, G)
    pa = _pyramid(fa)
    pb = _pyramid(fb)

    uab, vab = _dense_flow(pa, pb)
    uba, vba = _dense_flow(pb, pa)

    # Pixels 59..68 are the 10x10 block centred between 63 and 64.
    sl = (slice(59, 69), slice(59, 69))
    u = 0.5 * (float(np.mean(uab[sl])) - float(np.mean(uba[sl])))
    v = 0.5 * (float(np.mean(vab[sl])) - float(np.mean(vba[sl])))
    return u, v
