import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    r = np.asarray(I, float) - np.asarray(G, float)
    return nd.gaussian_filter(r, 0.65) - nd.gaussian_filter(r, 2.3)


def _sub3(a, b, c):
    den = a - 2.0 * b + c
    if den >= -1e-10:
        return 0.0
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def _corr_shift(p, q, w):
    n = p.shape[0]
    c = n // 2
    R = 11
    Fp = np.fft.fft2(w * p)
    Fq = np.fft.fft2(q)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(Fp) * Fq).real)
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    y = c - R + iy
    x = c - R + ix
    sx = _sub3(C[y, x - 1], C[y, x], C[y, x + 1]) if 0 < x < n - 1 else 0.0
    sy = _sub3(C[y - 1, x], C[y, x], C[y + 1, x]) if 0 < y < n - 1 else 0.0
    return float(x - c + sx), float(y - c + sy)


def estimate(A, B, G):
    a0 = _prep(A, G)
    b0 = _prep(B, G)
    n = 128
    yyf, xxf = np.mgrid[:n, :n].astype(float)
    rf2 = (xxf - 63.5) ** 2 + (yyf - 63.5) ** 2
    wg = np.exp(-rf2 / (2.0 * 24.0 * 24.0))

    uf, vf = _corr_shift(a0, b0, wg)
    ur, vr = _corr_shift(b0, a0, wg)
    u0 = 0.5 * (uf - ur)
    v0 = 0.5 * (vf - vr)

    k0, nc = 12, 104
    Y, X = np.mgrid[k0:k0 + nc, k0:k0 + nc].astype(float)
    c = 63.5
    dx = X - c
    dy = Y - c
    xb = dx / 10.0
    yb = dy / 10.0
    Bmat = np.stack([np.ones_like(xb), xb, yb,
                     xb * xb, xb * yb, yb * yb], axis=-1).reshape(-1, 6)

    p = np.zeros(12, float)
    p[0] = u0
    p[6] = v0

    r2 = dx * dx + dy * dy
    clipv = np.array([1.5, 0.8, 0.8, 0.4, 0.4, 0.4,
                      1.5, 0.8, 0.8, 0.4, 0.4, 0.4])
    rel = np.array([1e-7, 1.5e-3, 1.5e-3, 1.2e-2, 1.2e-2, 1.2e-2,
                    1e-7, 1.5e-3, 1.5e-3, 1.2e-2, 1.2e-2, 1.2e-2, 1e-7])

    stages = ((1.8, 17.0, 5), (0.9, 13.5, 4), (0.35, 11.0, 4))
    for sg, sigw, its in stages:
        asm = nd.gaussian_filter(a0, sg)
        bsm = nd.gaussian_filter(b0, sg)
        af = nd.spline_filter(asm, order=3, mode='nearest')
        bf = nd.spline_filter(bsm, order=3, mode='nearest')

        spa = np.exp(-r2 / (2.0 * sigw * sigw))
        spa[r2 > (2.6 * sigw) ** 2] = 0.0
        spaf = spa.ravel()
        sw0 = float(spaf.sum()) + 1e-12

        for _ in range(its):
            u = (Bmat @ p[:6]).reshape(nc, nc)
            v = (Bmat @ p[6:12]).reshape(nc, nc)
            yyB = Y + 0.5 * v
            xxB = X + 0.5 * u
            yyA = Y - 0.5 * v
            xxA = X - 0.5 * u

            bw = nd.map_coordinates(bf, [yyB, xxB], order=3,
                                    mode='nearest', prefilter=False)
            aw = nd.map_coordinates(af, [yyA, xxA], order=3,
                                    mode='nearest', prefilter=False)
            res = bw - aw
            gyb, gxb = np.gradient(bw)
            gya, gxa = np.gradient(aw)
            gx = 0.5 * (gxb + gxa)
            gy = 0.5 * (gyb + gya)

            valid = ((xxB > 1.0) & (xxB < n - 1.0) &
                     (yyB > 1.0) & (yyB < n - 1.0) &
                     (xxA > 1.0) & (xxA < n - 1.0) &
                     (yyA > 1.0) & (yyA < n - 1.0))
            validf = valid.ravel().astype(float)

            rf = res.ravel()
            mu = float((spaf * rf).sum() / sw0)
            rc = rf - mu
            rms = float(np.sqrt((spaf * rc * rc).sum() / sw0)) + 1e-12
            wr = 1.0 / (1.0 + (rc / (2.5 * rms)) ** 2)
            w = spaf * wr * validf
            if w.sum() <= 1e-10:
                break

            gxf = gx.ravel()
            gyf = gy.ravel()
            M = nc * nc
            J = np.empty((M, 13), float)
            J[:, :6] = gxf[:, None] * Bmat
            J[:, 6:12] = gyf[:, None] * Bmat
            J[:, 12] = -1.0

            H = J.T @ (J * w[:, None])
            rhs = J.T @ (w * rf)
            diag = np.diag(H).copy()
            base = max(float(np.mean(diag[:12])), 1e-12)
            Hh = H.copy()
            for k in range(13):
                Hh[k, k] += rel[k] * max(diag[k], 0.05 * base)
            try:
                dp = np.linalg.solve(Hh, -rhs)
            except np.linalg.LinAlgError:
                dp = np.linalg.lstsq(Hh, -rhs, rcond=None)[0]

            dp[:12] = np.clip(dp[:12], -clipv, clipv)
            p += dp[:12]
            if np.max(np.abs(dp[:12])) < 1e-3:
                break

    u_mean = p[0] + 0.0825 * (p[3] + p[5])
    v_mean = p[6] + 0.0825 * (p[9] + p[11])
    return float(u_mean), float(v_mean)
