import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    p = nd.gaussian_filter(d, 0.65, mode='nearest')
    bg = nd.gaussian_filter(p, 5.0, mode='nearest')
    h = p - bg
    med = float(np.median(h))
    sig = 1.4826 * float(np.median(np.abs(h - med))) + 1e-9
    z = (h - med) / sig
    z = np.maximum(z - 0.45, 0.0)
    z = np.minimum(z, 14.0)
    return z.astype(np.float64)


def _fft_init(a, b):
    n = a.shape[0]
    y, x = np.mgrid[:n, :n].astype(float)
    r2 = (x - 63.5) ** 2 + (y - 63.5) ** 2
    w = np.exp(-r2 / (2.0 * 16.0 ** 2))
    aa = a * w
    F = np.conj(np.fft.fft2(aa)) * np.fft.fft2(b)
    C = np.fft.fftshift(np.real(np.fft.ifft2(F)))
    c = n // 2
    R = 9
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    jj, ii = j + c - R, i + c - R
    p0 = C[jj, ii]

    dx = 0.0
    denx = C[jj, ii - 1] - 2.0 * p0 + C[jj, ii + 1]
    if denx < -1e-12:
        dx = 0.5 * (C[jj, ii - 1] - C[jj, ii + 1]) / denx
    dy = 0.0
    deny = C[jj - 1, ii] - 2.0 * p0 + C[jj + 1, ii]
    if deny < -1e-12:
        dy = 0.5 * (C[jj - 1, ii] - C[jj + 1, ii]) / deny
    dx = float(np.clip(dx, -0.5, 0.5))
    dy = float(np.clip(dy, -0.5, 0.5))
    return dx + (ii - c), dy + (jj - c)


def _down2(a):
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] +
                   a[0::2, 1::2] + a[1::2, 1::2])


def _flow_level(a, b, u, v, iters, local_sig, field_sig, clip_step):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    gy_a, gx_a = np.gradient(a)

    for _ in range(iters):
        yy = Y + v
        xx = X + u
        mask = ((xx >= 0.0) & (xx <= n - 1.0) &
                (yy >= 0.0) & (yy <= n - 1.0)).astype(float)

        bw = nd.map_coordinates(b, [yy, xx], order=1, mode='constant', cval=0.0)
        gy_b, gx_b = np.gradient(bw)
        gx = 0.5 * (gx_a + gx_b)
        gy = 0.5 * (gy_a + gy_b)
        r = bw - a

        rr = np.abs(r[mask > 0.5])
        if rr.size:
            mad = 1.4826 * float(np.median(rr))
        else:
            mad = 1.0
        scale = max(1.0, 1.4 * mad)
        rw = 1.0 / (1.0 + (r / (2.2 * scale)) ** 2) * mask

        g11 = gx * gx * rw
        g12 = gx * gy * rw
        g22 = gy * gy * rw
        g1 = gx * r * rw
        g2 = gy * r * rw

        H11 = nd.gaussian_filter(g11, local_sig, mode='nearest')
        H12 = nd.gaussian_filter(g12, local_sig, mode='nearest')
        H22 = nd.gaussian_filter(g22, local_sig, mode='nearest')
        G1 = nd.gaussian_filter(g1, local_sig, mode='nearest')
        G2 = nd.gaussian_filter(g2, local_sig, mode='nearest')

        us = nd.gaussian_filter(u, field_sig, mode='nearest')
        vs = nd.gaussian_filter(v, field_sig, mode='nearest')

        tr = H11 + H22
        alpha = 0.07 * tr + 1e-4
        R1 = -G1 + alpha * (us - u)
        R2 = -G2 + alpha * (vs - v)

        A11 = H11 + alpha
        A22 = H22 + alpha
        det = A11 * A22 - H12 * H12
        good = det > 1e-10
        safe = np.where(good, det, 1.0)
        du = (A22 * R1 - H12 * R2) / safe
        dv = (-H12 * R1 + A11 * R2) / safe
        du = np.where(good, du, 0.0)
        dv = np.where(good, dv, 0.0)
        du = np.clip(du, -clip_step, clip_step)
        dv = np.clip(dv, -clip_step, clip_step)

        u = u + du
        v = v + dv
        u = nd.gaussian_filter(u, field_sig, mode='nearest')
        v = nd.gaussian_filter(v, field_sig, mode='nearest')

        if float(np.max(np.abs(du)) + np.max(np.abs(dv))) < 0.001:
            break

    return u, v


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    u0, v0 = _fft_init(a, b)
    u0 = float(np.clip(u0, -9.0, 9.0))
    v0 = float(np.clip(v0, -9.0, 9.0))

    a64, b64 = _down2(a), _down2(b)
    a32, b32 = _down2(a64), _down2(b64)

    n32 = a32.shape[0]
    u = np.full((n32, n32), u0 * n32 / 128.0, dtype=float)
    v = np.full((n32, n32), v0 * n32 / 128.0, dtype=float)
    u, v = _flow_level(a32, b32, u, v, 8, 1.25, 0.35, 0.65)

    u = nd.zoom(u, 2.0, order=1) * 2.0
    v = nd.zoom(v, 2.0, order=1) * 2.0
    a64 = a64[:u.shape[0], :u.shape[1]]
    b64 = b64[:u.shape[0], :u.shape[1]]
    u, v = _flow_level(a64, b64, u, v, 6, 2.5, 0.55, 0.55)

    u = nd.zoom(u, 2.0, order=1) * 2.0
    v = nd.zoom(v, 2.0, order=1) * 2.0
    if u.shape != a.shape:
        u = u[:a.shape[0], :a.shape[1]]
        v = v[:a.shape[0], :a.shape[1]]
    u, v = _flow_level(a, b, u, v, 5, 5.0, 1.0, 0.45)

    uc = float(np.mean(u[59:69, 59:69]))
    vc = float(np.mean(v[59:69, 59:69]))
    return uc, vc
