import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(ac, bc, sigma=13.0, R=11):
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
    u = (i - R) + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v = (j - R) + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(u), float(v)


def _down2(f):
    f = nd.gaussian_filter(f, 0.8, mode='nearest')
    return f[::2, ::2]


def _upsample(f, shape):
    zy = shape[0] / float(f.shape[0])
    zx = shape[1] / float(f.shape[1])
    out = nd.zoom(f, (zy, zx), order=1, mode='nearest', prefilter=False)
    if out.shape != shape:
        p = np.zeros(shape, dtype=float)
        h = min(shape[0], out.shape[0])
        w = min(shape[1], out.shape[1])
        p[:h, :w] = out[:h, :w]
        out = p
    return out


def _conv1d_axis(img, ker, axis):
    n = img.shape[axis]
    m = len(ker) // 2
    if axis == 0:
        p = np.pad(img, ((m, m), (0, 0)), mode='edge')
        out = np.zeros(img.shape, dtype=np.complex128)
        for idx, k in enumerate(ker):
            j = idx - m
            start = m - j
            out += k * p[start:start + n, :]
    else:
        p = np.pad(img, ((0, 0), (m, m)), mode='edge')
        out = np.zeros(img.shape, dtype=np.complex128)
        for idx, k in enumerate(ker):
            j = idx - m
            start = m - j
            out += k * p[:, start:start + n]
    return out


def _gabor_bank(kmag=0.9, sig=2.3, m=6):
    j = np.arange(-m, m + 1, dtype=float)
    g = np.exp(-(j * j) / (2.0 * sig * sig))
    g /= (g.sum() + 1e-12)
    bank = []
    for th in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
        kx = kmag * np.cos(th)
        ky = kmag * np.sin(th)
        hx = g * np.exp(1j * kx * j)
        hy = g * np.exp(1j * ky * j)
        bank.append((kx, ky, hx, hy))
    return bank


def _gabor_response(img, hx, hy):
    z = _conv1d_axis(img.astype(float), hx, axis=1)
    z = _conv1d_axis(z, hy, axis=0)
    return z


def _phase_level(a, b, u, v, sigma_s, iters):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    u = u.copy()
    v = v.copy()

    bank = _gabor_bank(kmag=0.9, sig=2.2, m=6)
    ZA = []
    for _, _, hx, hy in bank:
        ZA.append(_gabor_response(a, hx, hy))
    AA = [np.abs(z) for z in ZA]

    lim = 0.75 if n >= 64 else 0.60

    for _ in range(iters):
        bw = nd.map_coordinates(b, [Y + v, X + u], order=1, mode='nearest')

        Sxx = np.zeros((n, n), dtype=float)
        Syy = np.zeros((n, n), dtype=float)
        Sxy = np.zeros((n, n), dtype=float)
        Bx = np.zeros((n, n), dtype=float)
        By = np.zeros((n, n), dtype=float)

        for (kx, ky, hx, hy), za, aa in zip(bank, ZA, AA):
            zb = _gabor_response(bw, hx, hy)
            ab = np.abs(zb)
            ang = np.angle(zb * np.conj(za))

            # Amplitude product is the reliability; suppress near-pi phases.
            c = np.cos(0.5 * ang)
            w = aa * ab * (c * c)
            rhs = -ang

            Sxx += nd.gaussian_filter(w * (kx * kx), sigma_s, mode='nearest')
            Syy += nd.gaussian_filter(w * (ky * ky), sigma_s, mode='nearest')
            Sxy += nd.gaussian_filter(w * (kx * ky), sigma_s, mode='nearest')
            Bx += nd.gaussian_filter(w * kx * rhs, sigma_s, mode='nearest')
            By += nd.gaussian_filter(w * ky * rhs, sigma_s, mode='nearest')

        tr = float(np.median(Sxx + Syy))
        reg = 0.035 * tr + 1e-10
        A11 = Sxx + reg
        A22 = Syy + reg
        det = A11 * A22 - Sxy * Sxy + 1e-12

        du = (A22 * Bx - Sxy * By) / det
        dv = (A11 * By - Sxy * Bx) / det

        du = np.nan_to_num(du, nan=0.0, posinf=0.0, neginf=0.0)
        dv = np.nan_to_num(dv, nan=0.0, posinf=0.0, neginf=0.0)

        du = np.clip(du, -lim, lim)
        dv = np.clip(dv, -lim, lim)
        du = nd.gaussian_filter(du, 0.7, mode='nearest')
        dv = nd.gaussian_filter(dv, 0.7, mode='nearest')

        u += du
        v += dv

        # Very light coupling to keep empty/noisy pixels stable.
        if n >= 64:
            u = 0.94 * u + 0.06 * nd.gaussian_filter(u, 1.0, mode='nearest')
            v = 0.94 * v + 0.06 * nd.gaussian_filter(v, 1.0, mode='nearest')
        else:
            u = 0.90 * u + 0.10 * nd.gaussian_filter(u, 1.0, mode='nearest')
            v = 0.90 * v + 0.10 * nd.gaussian_filter(v, 1.0, mode='nearest')

        u = np.clip(u, -11.0, 11.0)
        v = np.clip(v, -11.0, 11.0)

        if max(float(np.max(np.abs(du))), float(np.max(np.abs(dv)))) < 1.5e-3:
            break

    return u, v


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a = A - G
    b = B - G

    q = np.concatenate([a.ravel(), b.ravel()])
    med = float(np.median(q))
    a -= med
    b -= med
    sc = 1.4826 * float(np.median(np.abs(q - med))) + 1e-9
    a /= sc
    b /= sc

    # Coarse global initialization from the central 64 x 64 pixels.
    k = (a.shape[0] - 64) // 2
    ac = a[k:k + 64, k:k + 64]
    bc = b[k:k + 64, k:k + 64]
    u0, v0 = _init_shift(
        nd.gaussian_filter(ac, 0.9, mode='nearest'),
        nd.gaussian_filter(bc, 0.9, mode='nearest'),
        sigma=13.0, R=11
    )

    a1 = _down2(a)
    b1 = _down2(b)
    a2 = _down2(a1)
    b2 = _down2(b1)

    u = np.full(a2.shape, u0 / 4.0, dtype=float)
    v = np.full(a2.shape, v0 / 4.0, dtype=float)

    levels = [(a2, b2, 2.0, 6),
              (a1, b1, 2.3, 5),
              (a, b, 2.6, 6)]

    prev = None
    for idx, (aa, bb, sig, its) in enumerate(levels):
        if idx > 0:
            u = _upsample(u, aa.shape) * 2.0
            v = _upsample(v, aa.shape) * 2.0
        u, v = _phase_level(aa, bb, u, v, sig, its)
        prev = aa.shape

    u_c = float(u[59:69, 59:69].mean())
    v_c = float(v[59:69, 59:69].mean())
    return float(np.clip(u_c, -10.0, 10.0)), float(np.clip(v_c, -10.0, 10.0))
