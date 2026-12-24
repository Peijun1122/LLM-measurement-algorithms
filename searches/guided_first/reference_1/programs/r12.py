import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(a, b, sigma=13.0, R=11):
    n = a.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sigma * sigma))
    aa = (a - a.mean()) * win
    bb = (b - b.mean()) * win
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


def _gabor_bank(n, kmag, sig=2.2, m=7):
    d = np.arange(-m, m + 1, dtype=float)
    X, Y = np.meshgrid(d, d)
    G0 = np.exp(-(X * X + Y * Y) / (2.0 * sig * sig))
    G0 /= (G0.sum() + 1e-12)
    iy = np.arange(-m, m + 1) % n
    ix = np.arange(-m, m + 1) % n
    bank = []
    for th in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
        kx = kmag * np.cos(th)
        ky = kmag * np.sin(th)
        H0 = G0 * np.exp(1j * (kx * X + ky * Y))
        K = np.zeros((n, n), dtype=np.complex128)
        K[np.ix_(iy, ix)] = H0
        bank.append((kx, ky, np.fft.fft2(K)))
    return bank


def _flow_level(aa, bb, u, v, sigma_s, kmag, iters, order):
    n = aa.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    bank = _gabor_bank(n, kmag)

    FA = np.fft.fft2(aa)
    ZA = []
    AA = []
    for _, _, H in bank:
        z = np.fft.ifft2(FA * H)
        ZA.append(z)
        AA.append(np.abs(z))

    gya, gxa = np.gradient(aa)
    u = u.copy()
    v = v.copy()

    if n <= 32:
        lim = 1.0
    elif n <= 64:
        lim = 0.8
    else:
        lim = 0.55

    for _ in range(iters):
        bw = nd.map_coordinates(bb, [Y + v, X + u],
                                order=order, mode='nearest')
        FB = np.fft.fft2(bw)

        PSxx = np.zeros((n, n), dtype=float)
        PSyy = np.zeros((n, n), dtype=float)
        PSxy = np.zeros((n, n), dtype=float)
        PBx = np.zeros((n, n), dtype=float)
        PBy = np.zeros((n, n), dtype=float)

        for (kx, ky, H), za, aa_amp in zip(bank, ZA, AA):
            zb = np.fft.ifft2(FB * H)
            ab = np.abs(zb)
            ang = np.angle(zb * np.conj(za))
            c = np.cos(0.5 * ang)
            w = aa_amp * ab * (c * c)
            rhs = -ang

            PSxx += w * (kx * kx)
            PSyy += w * (ky * ky)
            PSxy += w * (kx * ky)
            PBx += w * kx * rhs
            PBy += w * ky * rhs

        # Robust gradient constraint, used as a stabilizer and as a
        # complementary normal equation to the spectral phase constraint.
        gyn, gxn = np.gradient(bw)
        gx = 0.5 * (gxa + gxn)
        gy = 0.5 * (gya + gyn)
        r = bw - aa
        med = float(np.median(r))
        rr = r - med
        sc = 1.4826 * float(np.median(np.abs(rr))) + 1e-4
        rw = 1.0 / (1.0 + (rr / (2.2 * sc)) ** 2)

        LSxx = rw * gx * gx
        LSyy = rw * gy * gy
        LSxy = rw * gx * gy
        LBx = -rw * gx * rr
        LBy = -rw * gy * rr

        mp = float(np.mean(PSxx + PSyy)) + 1e-12
        ml = float(np.mean(LSxx + LSyy)) + 1e-12
        pw = 0.55

        Sxx = nd.gaussian_filter(PSxx / mp + pw * LSxx / ml,
                                 sigma_s, mode='nearest')
        Syy = nd.gaussian_filter(PSyy / mp + pw * LSyy / ml,
                                 sigma_s, mode='nearest')
        Sxy = nd.gaussian_filter(PSxy / mp + pw * LSxy / ml,
                                 sigma_s, mode='nearest')
        Bx = nd.gaussian_filter(PBx / mp + pw * LBx / ml,
                                sigma_s, mode='nearest')
        By = nd.gaussian_filter(PBy / mp + pw * LBy / ml,
                                sigma_s, mode='nearest')

        tr = float(np.mean(Sxx + Syy)) + 1e-9
        reg = 0.018 * tr + 1e-6
        A11 = Sxx + reg
        A22 = Syy + reg
        A12 = Sxy
        det = np.maximum(A11 * A22 - A12 * A12, 1e-10)

        du = (A22 * Bx - A12 * By) / det
        dv = (A11 * By - A12 * Bx) / det

        du = np.nan_to_num(du, nan=0.0, posinf=0.0, neginf=0.0)
        dv = np.nan_to_num(dv, nan=0.0, posinf=0.0, neginf=0.0)
        du = np.clip(du, -lim, lim)
        dv = np.clip(dv, -lim, lim)
        du = nd.gaussian_filter(du, 0.65, mode='nearest')
        dv = nd.gaussian_filter(dv, 0.65, mode='nearest')

        u += du
        v += dv

        u = 0.90 * u + 0.10 * nd.gaussian_filter(u, 1.0, mode='nearest')
        v = 0.90 * v + 0.10 * nd.gaussian_filter(v, 1.0, mode='nearest')

        u = np.clip(u, -11.0, 11.0)
        v = np.clip(v, -11.0, 11.0)

        if max(float(np.max(np.abs(du))),
               float(np.max(np.abs(dv)))) < 1e-3:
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

    levels = [
        (a2, b2, 2.3, 0.55, 5, 1),
        (a1, b1, 2.5, 0.75, 5, 1),
        (a,  b,  2.9, 0.95, 6, 3),
    ]

    for idx, (aa, bb, sig, kmag, its, order) in enumerate(levels):
        if idx > 0:
            u = _upsample(u, aa.shape) * 2.0
            v = _upsample(v, aa.shape) * 2.0
        u, v = _flow_level(aa, bb, u, v, sig, kmag, its, order)

    u_c = float(u[59:69, 59:69].mean())
    v_c = float(v[59:69, 59:69].mean())
    return float(np.clip(u_c, -11.0, 11.0)), float(np.clip(v_c, -11.0, 11.0))
