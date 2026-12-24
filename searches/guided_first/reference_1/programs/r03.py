import numpy as np
from scipy import ndimage as nd


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _coarse_shift(a, b):
    n = a.shape[0]
    y, x = np.mgrid[:n, :n].astype(float)
    w = np.exp(-(((x - (n - 1) / 2.0) ** 2 + (y - (n - 1) / 2.0) ** 2) /
                 (2.0 * 26.0 * 26.0)))
    aa = np.maximum(a, 0.0) * w
    bb = np.maximum(b, 0.0) * w
    aa -= aa.mean()
    bb -= bb.mean()
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) *
                                      np.fft.fft2(bb)).real)
    c0 = n // 2
    R = 11
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = i - R + _parab(S[j, i - 1], S[j, i], S[j, i + 1])
    v = j - R + _parab(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(u), float(v)


def _detect(f, max_n=80):
    # Gaussian blob matched filter; particles are 2-3 px wide.
    sm = nd.gaussian_filter(f, 0.75, mode='nearest')
    dog = nd.gaussian_filter(f, 0.7, mode='nearest') - \
          nd.gaussian_filter(f, 2.2, mode='nearest')
    pos = np.maximum(dog, 0.0)
    # local maxima in 3x3
    mxf = nd.maximum_filter(pos, size=3, mode='nearest')
    # robust threshold
    med = float(np.median(pos)) + 1e-9
    mad = 1.4826 * float(np.median(np.abs(pos - med))) + 1e-9
    thr = med + max(2.8 * mad, 0.025 * float(pos.max()))
    yy, xx = np.where((pos == mxf) & (pos > thr))
    if yy.size == 0:
        return np.zeros((0, 2)), np.zeros(0)
    vals = pos[yy, xx]
    order = np.argsort(vals)[::-1][:max_n]
    yy = yy[order]
    xx = xx[order]
    vals = vals[order]

    pts = []
    qs = []
    ny, nx = f.shape
    for y0, x0, val in zip(yy, xx, vals):
        if y0 < 2 or x0 < 2 or y0 >= ny - 2 or x0 >= nx - 2:
            continue
        patch = np.maximum(sm[y0 - 2:y0 + 3, x0 - 2:x0 + 3] -
                           float(np.median(sm[y0 - 3:y0 + 4, x0 - 3:x0 + 4])),
                           0.0)
        # centre-of-mass refinement around the local maximum
        s = float(patch.sum())
        if s <= 1e-9:
            pts.append((float(x0), float(y0)))
            qs.append(float(val))
            continue
        gy, gx = np.mgrid[-2:3, -2:3].astype(float)
        cx = x0 + float((patch * gx).sum() / s)
        cy = y0 + float((patch * gy).sum() / s)
        pts.append((cx, cy))
        qs.append(float(val))
    if not pts:
        return np.zeros((0, 2)), np.zeros(0)
    return np.asarray(pts, float), np.asarray(qs, float)


def _match(PA, QA, PB, QB, u0, v0):
    if len(PA) == 0 or len(PB) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    # predicted positions of A particles in B using coarse shift
    pred = PA + np.array([u0, v0])
    d2 = ((pred[:, None, :] - PB[None, :, :]) ** 2).sum(axis=2)
    ia = np.argmin(d2, axis=1)
    jb = np.argmin(d2, axis=0)
    out_pa = []
    out_d = []
    out_q = []
    for i in range(len(PA)):
        j = int(ia[i])
        if jb[j] != i:
            continue
        dist = np.sqrt(float(d2[i, j]))
        # local search radius: coarse shift plus generous tolerance
        if dist > 4.2:
            continue
        d = PB[j] - PA[i]
        if abs(d[0]) > 10.5 or abs(d[1]) > 10.5:
            continue
        out_pa.append(PA[i])
        out_d.append(d)
        out_q.append(np.sqrt(max(QA[i], 1e-12) * max(QB[j], 1e-12)))
    if not out_pa:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    return np.asarray(out_pa), np.asarray(out_d), np.asarray(out_q)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    a = A - G
    b = B - G
    a -= np.median(a)
    b -= np.median(b)
    # scale both frames identically
    sc = max(float(np.median(np.abs(np.concatenate([a.ravel(), b.ravel()])))), 1e-6)
    a /= sc
    b /= sc

    # mild denoising before coarse registration
    af = nd.gaussian_filter(a, 0.65, mode='nearest')
    bf = nd.gaussian_filter(b, 0.65, mode='nearest')
    u0, v0 = _coarse_shift(af, bf)

    PA, QA = _detect(a)
    PB, QB = _detect(b)
    P, D, Q = _match(PA, QA, PB, QB, u0, v0)

    if len(P) >= 4:
        # local coordinates centred on 63.5, 63.5
        x = P[:, 0] - 63.5
        y = P[:, 1] - 63.5
        r = np.sqrt(x * x + y * y)
        # emphasize particles near the centre, with enough spread for a quadratic fit
        w0 = np.exp(-(r / 34.0) ** 2) * (0.25 + Q)
        w0 *= (r < 62.0)
        # initial robust quadratic fit
        xn = x / 32.0
        yn = y / 32.0
        M = np.stack([np.ones_like(xn), xn, yn,
                      xn * xn, xn * yn, yn * yn], axis=1)
        au = np.zeros(6)
        av = np.zeros(6)
        w = w0.copy()
        for it in range(5):
            if w.sum() < 1e-9:
                break
            Hm = M.T @ (M * w[:, None])
            tr = float(np.trace(Hm)) / 6.0 + 1e-12
            Hm = Hm + np.diag([0.0, 1e-4, 1e-4, 2e-2, 2e-2, 2e-2]) * tr
            Hm = Hm + np.eye(6) * (1e-10 * tr + 1e-15)
            try:
                au = np.linalg.solve(Hm, M.T @ (w * D[:, 0]))
                av = np.linalg.solve(Hm, M.T @ (w * D[:, 1]))
            except np.linalg.LinAlgError:
                break
            ru = D[:, 0] - M @ au
            rv = D[:, 1] - M @ av
            rr = np.sqrt(ru * ru + rv * rv)
            sc2 = 1.4826 * float(np.median(np.abs(rr - np.median(rr)))) + 0.08
            rob = 1.0 / (1.0 + (rr / (2.3 * sc2)) ** 2)
            w = w0 * rob
        k2 = 8.25 / (32.0 * 32.0)
        uc = float(au[0] + k2 * (au[3] + au[5]))
        vc = float(av[0] + k2 * (av[3] + av[5]))
        return uc, vc

    # fallback: coarse shift, refined only if very few particles
    return float(u0), float(v0)
