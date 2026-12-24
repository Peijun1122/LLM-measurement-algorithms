import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(ac, bc, sigma=15.0, R=11):
    n = ac.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sigma * sigma))
    aa = (ac - ac.mean()) * win
    bb = (bc - bc.mean()) * win
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = i - R + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v = j - R + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(u), float(v)


def _down2(f):
    f = nd.gaussian_filter(f, 0.8, mode='nearest')
    return f[::2, ::2]


def _upsample(f, shape):
    zy = shape[0] / float(f.shape[0])
    zx = shape[1] / float(f.shape[1])
    out = nd.zoom(f, (zy, zx), order=1, mode='nearest', prefilter=False)
    if out.shape != shape:
        out = out[:shape[0], :shape[1]]
        if out.shape != shape:
            p = np.zeros(shape, dtype=float)
            p[:out.shape[0], :out.shape[1]] = out
            out = p
    return out


def _dense_level(a, b, u, v, sigma_s, iters, order):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    u = u.copy()
    v = v.copy()

    for _ in range(iters):
        bw = nd.map_coordinates(b, [Y + v, X + u],
                                order=order, mode='nearest')
        r = bw - a

        gya, gxa = np.gradient(a)
        gyb, gxb = np.gradient(bw)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        med = float(np.median(r))
        rr = r - med
        sc = 1.4826 * float(np.median(np.abs(rr))) + 1e-4
        rw = 1.0 / (1.0 + (rr / (2.2 * sc)) ** 2)

        wgx2 = nd.gaussian_filter(rw * gx * gx, sigma_s, mode='nearest')
        wgy2 = nd.gaussian_filter(rw * gy * gy, sigma_s, mode='nearest')
        wgxy = nd.gaussian_filter(rw * gx * gy, sigma_s, mode='nearest')
        bx = nd.gaussian_filter(rw * gx * rr, sigma_s, mode='nearest')
        by = nd.gaussian_filter(rw * gy * rr, sigma_s, mode='nearest')

        tr = wgx2 + wgy2
        reg = 1e-3 * (float(np.median(tr)) + 1e-6)
        lam = 0.035
        A11 = wgx2 + reg + lam * (float(np.median(wgx2)) + 1e-5)
        A22 = wgy2 + reg + lam * (float(np.median(wgy2)) + 1e-5)
        A12 = wgxy
        det = A11 * A22 - A12 * A12 + 1e-12

        du = -(A22 * bx - A12 * by) / det
        dv = -(-A12 * bx + A11 * by) / det

        lim = 1.0 if n > 64 else 0.75
        du = np.clip(du, -lim, lim)
        dv = np.clip(dv, -lim, lim)

        # Damp isolated wrong estimates before moving the field.
        du = nd.gaussian_filter(du, 0.9, mode='nearest')
        dv = nd.gaussian_filter(dv, 0.9, mode='nearest')

        u += du
        v += dv

        # Very light smoothing keeps the field locally adaptive while
        # preventing random motion in empty dim regions.
        u = 0.85 * u + 0.15 * nd.gaussian_filter(u, 1.2, mode='nearest')
        v = 0.85 * v + 0.15 * nd.gaussian_filter(v, 1.2, mode='nearest')

        u = np.clip(u, -11.0, 11.0)
        v = np.clip(v, -11.0, 11.0)

        if max(float(np.max(np.abs(du))), float(np.max(np.abs(dv)))) < 1e-3:
            break

    return u, v


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a = A - G
    b = B - G
    med = 0.5 * (float(np.median(a)) + float(np.median(b)))
    a -= med
    b -= med

    q = np.concatenate([a.ravel(), b.ravel()])
    sc = 1.4826 * float(np.median(np.abs(q - np.median(q)))) + 1e-9
    a /= sc
    b /= sc

    # Broad centre-weighted initialization on the central 64 x 64 pixels.
    k = (a.shape[0] - 64) // 2
    ac = a[k:k + 64, k:k + 64]
    bc = b[k:k + 64, k:k + 64]
    a0 = nd.gaussian_filter(ac, 0.9, mode='nearest')
    b0 = nd.gaussian_filter(bc, 0.9, mode='nearest')
    u0, v0 = _init_shift(a0, b0, sigma=14.0, R=11)

    # Build a small image pyramid for local dense registration.
    a1 = _down2(a)
    b1 = _down2(b)
    a2 = _down2(a1)
    b2 = _down2(b1)

    levels = [(a2, b2, 2.4, 6, 1),
              (a1, b1, 2.6, 5, 1),
              (a, b, 3.2, 6, 3)]

    shape = a2.shape
    u = np.full(shape, u0 / 4.0, dtype=float)
    v = np.full(shape, v0 / 4.0, dtype=float)

    prev_shape = shape
    for idx, (aa, bb, sig, its, order) in enumerate(levels):
        if idx > 0:
            u = _upsample(u, aa.shape) * 2.0
            v = _upsample(v, aa.shape) * 2.0
        u, v = _dense_level(aa, bb, u, v, sig, its, order)
        prev_shape = aa.shape

    # Exact mean over the central 10 x 10 pixels (rows/cols 59..68).
    u_c = float(u[59:69, 59:69].mean())
    v_c = float(v[59:69, 59:69].mean())
    return u_c, v_c
