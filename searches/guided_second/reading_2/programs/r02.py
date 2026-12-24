import numpy as np
from scipy import ndimage as nd


def _prep(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    ra = A - G
    rb = B - G
    # Remove remaining slow illumination/background mismatch, then lightly denoise.
    ra = ra - nd.gaussian_filter(ra, 4.5, mode='nearest')
    rb = rb - nd.gaussian_filter(rb, 4.5, mode='nearest')
    ra = nd.gaussian_filter(ra, 0.55, mode='nearest')
    rb = nd.gaussian_filter(rb, 0.55, mode='nearest')
    both = np.concatenate((ra.ravel(), rb.ravel()))
    med = float(np.median(both))
    ra -= med
    rb -= med
    mad = 1.4826 * float(np.median(np.abs(both - med)))
    if mad < 1e-7:
        mad = float(np.std(both)) + 1e-7
    ra = np.clip(ra / mad, -14.0, 14.0)
    rb = np.clip(rb / mad, -14.0, 14.0)
    return ra, rb


def _coarse_init(a, b):
    h, w = a.shape
    Y, X = np.mgrid[:h, :w].astype(float)
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    sig = max(h, w) * 0.27
    win = np.exp(-((Y - cy) ** 2 + (X - cx) ** 2) / (2.0 * sig * sig))
    sw = np.sum(win) + 1e-12
    ma = np.sum(a * win) / sw
    mb = np.sum(b * win) / sw
    aw = (a - ma) * win
    bw = (b - mb) * win
    na = np.sqrt(np.sum(aw * aw)) + 1e-12
    nb = np.sqrt(np.sum(bw * bw)) + 1e-12

    R = 2
    scores = np.empty((2 * R + 1, 2 * R + 1), float)
    for j, dy in enumerate(range(-R, R + 1)):
        for i, dx in enumerate(range(-R, R + 1)):
            # result[x] = B[x + displacement]
            rolled = np.roll(bw, (-dy, -dx), axis=(0, 1))
            scores[j, i] = np.sum(aw * rolled) / (na * nb)

    # Soft arg-max is invariant under A<->B and displacement negation.
    z = scores - np.max(scores)
    ww = np.exp(z / 0.02)
    sw2 = np.sum(ww) + 1e-12
    gx = np.arange(-R, R + 1, dtype=float)
    gy = np.arange(-R, R + 1, dtype=float)
    u0 = float(np.sum(ww * gx[None, :]) / sw2)
    v0 = float(np.sum(ww * gy[:, None]) / sw2)
    u = np.full((h, w), u0, float)
    v = np.full((h, w), v0, float)
    return u, v


def estimate(A, B, G):
    ra, rb = _prep(A, B, G)

    # Four pyramid levels: 128, 64, 32, 16.
    pa = [ra]
    pb = [rb]
    for _ in range(3):
        pa.append(nd.gaussian_filter(pa[-1], 1.0, mode='nearest')[::2, ::2])
        pb.append(nd.gaussian_filter(pb[-1], 1.0, mode='nearest')[::2, ::2])

    prev_u = None
    prev_v = None

    # Coarse-to-fine aggregation widths, in pixels of the current level.
    agg_sigmas = [2.0, 2.2, 2.4, 2.8]   # index 0 = 128, index 3 = 16
    iterations = [4, 5, 6, 7]

    for idx in range(3, -1, -1):
        a = pa[idx]
        b = pb[idx]
        h, w = a.shape
        Y, X = np.mgrid[:h, :w].astype(float)

        if prev_u is None:
            du, dv = _coarse_init(a, b)
        else:
            fy = h / float(prev_u.shape[0])
            fx = w / float(prev_u.shape[1])
            du = nd.zoom(prev_u, (fy, fx), order=1, mode='nearest') * fx
            dv = nd.zoom(prev_v, (fy, fx), order=1, mode='nearest') * fy

        agg = agg_sigmas[idx]
        iters = iterations[idx]
        spl_a = spl_b = None
        if idx == 0:
            spl_a = nd.spline_filter(a, order=3, mode='nearest')
            spl_b = nd.spline_filter(b, order=3, mode='nearest')

        scale_full = 128.0 / float(h)
        max_mag = 10.5 / scale_full

        for it in range(iters):
            use_cubic = (idx == 0 and it >= max(0, iters - 2))
            if use_cubic:
                order = 3
                # Symmetric midpoint warping: B(z+d/2) and A(z-d/2).
                yb = Y + 0.5 * dv
                xb = X + 0.5 * du
                ya = Y - 0.5 * dv
                xa = X - 0.5 * du
                Bw = nd.map_coordinates(spl_b, [yb, xb], order=3,
                                        mode='nearest', prefilter=False)
                Aw = nd.map_coordinates(spl_a, [ya, xa], order=3,
                                        mode='nearest', prefilter=False)
                margin = 2
            else:
                yb = Y + 0.5 * dv
                xb = X + 0.5 * du
                ya = Y - 0.5 * dv
                xa = X - 0.5 * du
                Bw = nd.map_coordinates(b, [yb, xb], order=1,
                                        mode='nearest', prefilter=False)
                Aw = nd.map_coordinates(a, [ya, xa], order=1,
                                        mode='nearest', prefilter=False)
                margin = 1

            valid = ((yb >= margin) & (yb <= h - 1 - margin) &
                     (xb >= margin) & (xb <= w - 1 - margin) &
                     (ya >= margin) & (ya <= h - 1 - margin) &
                     (xa >= margin) & (xa <= w - 1 - margin))
            nv = int(np.sum(valid))
            if nv < 16:
                break

            r = Bw - Aw
            rv = r[valid]
            rmed = float(np.median(rv))
            r = r - rmed
            rv = r[valid]

            mad = 1.4826 * float(np.median(np.abs(rv)))
            rms = float(np.sqrt(np.mean(rv * rv)))
            # Keep true mismatched particles active at coarse levels, but
            # downweight extreme occlusions/outliers.
            sig = max(mad, 0.35 * rms, 1e-3)
            wgt = valid.astype(float) / (1.0 + (r / (2.2 * sig)) ** 2)

            gAy, gAx = np.gradient(Aw)
            gBy, gBx = np.gradient(Bw)
            gx = 0.5 * (gAx + gBx)
            gy = 0.5 * (gAy + gBy)

            st = np.stack((wgt * gx * gx,
                           wgt * gx * gy,
                           wgt * gy * gy,
                           wgt * gx * r,
                           wgt * gy * r), axis=0)
            sm = nd.gaussian_filter(st, sigma=(0.0, agg, agg), mode='nearest')
            hxx, hxy, hyy, bx, by = sm[0], sm[1], sm[2], sm[3], sm[4]

            tr = hxx + hyy
            lam = 1e-3 * tr + 1e-8
            hxx_r = hxx + lam
            hyy_r = hyy + lam
            det = hxx_r * hyy_r - hxy * hxy

            ddu = -(hyy_r * bx - hxy * by) / (det + 1e-12)
            ddv = -(hxx_r * by - hxy * bx) / (det + 1e-12)

            # Robust step limiting.
            mag = np.hypot(ddu, ddv)
            lim = 1.0
            fac = np.minimum(1.0, lim / (mag + 1e-12))
            ddu *= fac
            ddv *= fac

            du += ddu
            dv += ddv

            # Keep the field within the physical displacement range.
            mag2 = np.hypot(du, dv)
            fac2 = np.minimum(1.0, max_mag / (mag2 + 1e-12))
            du *= fac2
            dv *= fac2

            if float(np.median(mag)) < 1e-3:
                break

        prev_u = du
        prev_v = dv

    # Small symmetric median cleanup of isolated dense-field spikes.
    du = nd.median_filter(prev_u, size=3, mode='nearest')
    dv = nd.median_filter(prev_v, size=3, mode='nearest')

    h, w = du.shape
    k = h // 2 - 5
    return float(np.mean(du[k:k + 10, k:k + 10])), float(np.mean(dv[k:k + 10, k:k + 10]))
