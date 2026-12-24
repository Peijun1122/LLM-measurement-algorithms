import numpy as np
from scipy import ndimage as nd


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Static background is known: subtract it before any motion estimate.
    a = A - G
    b = B - G
    a -= np.median(a)
    b -= np.median(b)

    # Mild denoising; symmetric blur does not bias displacement.
    a = nd.gaussian_filter(a, 0.55, mode='nearest')
    b = nd.gaussian_filter(b, 0.55, mode='nearest')

    sc = np.sqrt(0.5 * (np.mean(a * a) + np.mean(b * b)))
    if not np.isfinite(sc) or sc < 1e-9:
        return 0.0, 0.0
    a /= sc
    b /= sc

    # Gaussian image pyramid, 128 -> 64 -> 32 -> 16.
    Ap = [a]
    Bp = [b]
    for _ in range(3):
        Ap.append(nd.gaussian_filter(Ap[-1], 0.75, mode='nearest')[::2, ::2])
        Bp.append(nd.gaussian_filter(Bp[-1], 0.75, mode='nearest')[::2, ::2])

    # Schedule from coarsest to finest: (iterations, field smoothing, K).
    schedule = {
        16: (48, 1.15, 0.8),
        32: (34, 1.00, 0.8),
        64: (22, 0.85, 0.75),
        128: (13, 0.65, 0.7),
    }

    u = v = None

    for lev in range(len(Ap) - 1, -1, -1):
        aa = Ap[lev]
        bb = Bp[lev]
        h, w = aa.shape

        if u is None:
            u = np.zeros((h, w), dtype=float)
            v = np.zeros((h, w), dtype=float)
        else:
            fy = h / float(u.shape[0])
            fx = w / float(u.shape[1])
            u = nd.zoom(u, (fy, fx), order=1, mode='nearest') * fy
            v = nd.zoom(v, (fy, fx), order=1, mode='nearest') * fx

        its, sig, K = schedule.get(h, (18, 0.9, 0.75))
        Y, X = np.mgrid[0:h, 0:w].astype(float)

        ay, ax = np.gradient(aa)
        bcoef = nd.spline_filter(bb, order=3, mode='nearest')

        for _ in range(its):
            # B sampled at x + displacement; we want B(x+u) ~= A(x).
            bw = nd.map_coordinates(
                bcoef, [Y + v, X + u],
                order=3, mode='nearest', prefilter=False
            )
            by, bx = np.gradient(bw)

            # Symmetric demons force, bounded for unmatched particles/noise.
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            diff = bw - aa
            den = gx * gx + gy * gy + (diff / K) ** 2 + 1e-7
            u += -diff * gx / den
            v += -diff * gy / den

            # Viscous regularization of the displacement field.
            u = nd.gaussian_filter(u, sig, mode='nearest')
            v = nd.gaussian_filter(v, sig, mode='nearest')

    # Mean displacement over the central 10 x 10 pixels.
    k0 = (128 - 10) // 2
    uu = float(np.mean(u[k0:k0 + 10, k0:k0 + 10]))
    vv = float(np.mean(v[k0:k0 + 10, k0:k0 + 10]))
    return uu, vv
