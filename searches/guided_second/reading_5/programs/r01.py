import numpy as np
from scipy import ndimage as nd


def _prep(A, G):
    r = np.asarray(A, float) - np.asarray(G, float)
    return nd.gaussian_filter(r, 0.85) - nd.gaussian_filter(r, 2.6)


def _peak_subpix(Z, R):
    L = Z.shape[0]
    iy, ix = np.unravel_index(np.argmax(Z), Z.shape)
    dx = ix - R
    dy = iy - R

    def one(a, b, c):
        den = a - 2.0 * b + c
        if den >= -1e-9:
            return 0.0
        return float(np.clip((a - c) / (2.0 * den), -0.5, 0.5))

    sx = one(Z[iy, ix - 1], Z[iy, ix], Z[iy, ix + 1]) if 0 < ix < L - 1 else 0.0
    sy = one(Z[iy - 1, ix], Z[iy, ix], Z[iy + 1, ix]) if 0 < iy < L - 1 else 0.0
    return dx + sx, dy + sy, float(Z[iy, ix])


def _vectors(im1, F2, F2sq, windows, R=9):
    N = im1.shape[0]
    idx = np.r_[np.arange(-R, 0), np.arange(0, R + 1)] % N
    gy, gx = np.mgrid[-R:R + 1, -R:R + 1]
    mask = (gx * gx + gy * gy) <= 9.0 * 9.0
    out = []

    for W, FW, S in windows:
        WA = W * im1
        SA = WA.sum()
        SA2 = (W * im1 * im1).sum()
        varA = SA2 - SA * SA / S
        if varA <= 1e-12:
            out.append((0.0, 0.0, -1.0, False))
            continue

        FWA = np.fft.fft2(WA)
        c1 = np.fft.ifft2(np.conj(FWA) * F2).real
        c2 = np.fft.ifft2(np.conj(FW) * F2).real
        c3 = np.fft.ifft2(np.conj(FW) * F2sq).real

        a1 = c1[np.ix_(idx, idx)]
        a2 = c2[np.ix_(idx, idx)]
        a3 = c3[np.ix_(idx, idx)]

        varB = a3 - a2 * a2 / S
        cov = a1 - SA * a2 / S
        den = np.sqrt(np.maximum(varA * varB, 1e-12))
        Z = cov / den
        Z = np.where(mask & (varB > 1e-12), np.clip(Z, -1.0, 1.0), -2.0)

        if np.max(Z) <= 0.015:
            out.append((0.0, 0.0, float(np.max(Z)), False))
            continue

        u, v, z = _peak_subpix(Z, R)
        out.append((u, v, z, True))
    return out


def _robust_fit(dx, dy, u, v, quality):
    n = len(u)
    if n == 0:
        return 0.0, 0.0
    x = np.asarray(dx, float) / 8.0
    y = np.asarray(dy, float) / 8.0
    if n >= 6:
        D = np.column_stack([np.ones(n), x, y, x * x, x * y, y * y])
        reg_scale = np.array([0.0, 1e-4, 1e-4, 0.025, 0.025, 0.025])
    elif n >= 3:
        D = np.column_stack([np.ones(n), x, y])
        reg_scale = np.array([0.0, 1e-4, 1e-4])
    else:
        w = np.maximum(np.asarray(quality, float), 0.01)
        w /= w.sum() + 1e-12
        return float((w * u).sum()), float((w * v).sum())

    q = np.clip(np.asarray(quality, float), 0.03, 0.85)
    spatial = np.exp(-0.10 * (x * x + y * y))
    base = q * spatial + 1e-3
    w = base.copy()
    uu = np.asarray(u, float)
    vv = np.asarray(v, float)

    for _ in range(4):
        H = D.T @ (D * w[:, None])
        H += np.diag(reg_scale * max(w.sum(), 1e-6)) + np.eye(D.shape[1]) * 1e-9
        try:
            cu = np.linalg.solve(H, D.T @ (w * uu))
            cv = np.linalg.solve(H, D.T @ (w * vv))
        except np.linalg.LinAlgError:
            cu = np.linalg.lstsq(D * np.sqrt(w)[:, None], uu * np.sqrt(w), rcond=None)[0]
            cv = np.linalg.lstsq(D * np.sqrt(w)[:, None], vv * np.sqrt(w), rcond=None)[0]
        ru = uu - D @ cu
        rv = vv - D @ cv
        rn = np.sqrt(ru * ru + rv * rv)
        scale = 1.4826 * np.median(rn) + 0.03
        hub = np.minimum(1.0, 1.6 * scale / np.maximum(rn, 1e-9))
        w = base * hub

    return float(cu[0]), float(cv[0])


def estimate(A, B, G):
    FA = _prep(A, G)
    FB = _prep(B, G)

    # Central 80 x 80 crop; global centre 63.5 is local 39.5.
    k0, N = 24, 80
    a = FA[k0:k0 + N, k0:k0 + N]
    b = FB[k0:k0 + N, k0:k0 + N]
    c = 39.5

    Y, X = np.mgrid[:N, :N].astype(float)
    offsets = (-7.0, 0.0, 7.0)
    centers = [(c + ox, c + oy) for oy in offsets for ox in offsets]
    sigma = 6.5

    windows = []
    for cx, cy in centers:
        W = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma * sigma))
        fw = np.fft.fft2(W)
        windows.append((W, fw, float(W.sum())))

    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)
    fa2 = np.fft.fft2(a * a)
    fb2 = np.fft.fft2(b * b)

    vf = _vectors(a, fb, fb2, windows)
    vb = _vectors(b, fa, fa2, windows)

    dxs, dys, us, vs, qs = [], [], [], [], []
    for i, (cx, cy) in enumerate(centers):
        uf, vf_, zf, okf = vf[i]
        ub, vb_, zb, okb = vb[i]
        if okf and okb:
            u = 0.5 * (uf - ub)
            v = 0.5 * (vf_ - vb_)
            q = 0.5 * (zf + zb)
        elif okf:
            u, v, q = uf, vf_, zf
        elif okb:
            u, v, q = -ub, -vb_, zb
        else:
            continue
        dxs.append(cx - c)
        dys.append(cy - c)
        us.append(u)
        vs.append(v)
        qs.append(q)

    u0, v0 = _robust_fit(dxs, dys, us, vs, qs)
    return float(u0), float(v0)
