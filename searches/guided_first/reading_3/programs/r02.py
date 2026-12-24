import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    P = P - nd.gaussian_filter(P, 6.0, mode='nearest')
    return P


def _detect(P):
    S = nd.gaussian_filter(P, 0.7, mode='nearest')
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-6
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    mask = (S == mx) & (S > med + 2.6 * sig)
    mask[:3, :] = False
    mask[-3:, :] = False
    mask[:, :3] = False
    mask[:, -3:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2), float)
    if ys.size > 2000:
        idx = np.argpartition(S[ys, xs], -2000)[-2000:]
        ys, xs = ys[idx], xs[idx]

    dxs = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], float)
    dys = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], float)
    den = np.zeros(ys.size, float)
    numx = np.zeros(ys.size, float)
    numy = np.zeros(ys.size, float)
    floor = med + 0.25 * sig
    for dy, dx in zip(dys.astype(int), dxs.astype(int)):
        v = S[ys + dy, xs + dx] - floor
        v = np.maximum(v, 0.0)
        den += v
        numx += v * dx
        numy += v * dy
    ok = den > 1e-9
    if not np.any(ok):
        return np.zeros((0, 2), float)
    x = xs[ok] + numx[ok] / den[ok]
    y = ys[ok] + numy[ok] / den[ok]
    return np.column_stack([y, x])


def _basis(x, y, deg):
    if deg == 6:
        return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    if deg == 3:
        return np.column_stack([np.ones_like(x), x, y])
    return np.ones((x.size, 1), float)


def _fit_points(pos, d, base_w):
    n = len(pos)
    if n == 0:
        z = np.zeros(6, float)
        return z, z.copy()
    x = (pos[:, 1] - 63.5) / 40.0
    y = (pos[:, 0] - 63.5) / 40.0
    if n >= 14:
        deg = 6
    elif n >= 5:
        deg = 3
    else:
        deg = 1
    B = _basis(x, y, deg)
    if deg == 1:
        cu = np.zeros(6, float)
        cv = np.zeros(6, float)
        cu[0] = float(np.median(d[:, 0]))
        cv[0] = float(np.median(d[:, 1]))
        return cu, cv

    bw = np.asarray(base_w, float)
    bw = np.maximum(bw, 0.0)
    if bw.sum() <= 1e-12:
        bw = np.ones(n, float)
    w = bw.copy()
    cu_s = np.zeros(deg, float)
    cv_s = np.zeros(deg, float)
    for _ in range(4):
        sw = np.sqrt(np.maximum(w, 0.0))
        Bu = B * sw[:, None]
        cu_s = np.linalg.lstsq(Bu, d[:, 0] * sw, rcond=None)[0]
        cv_s = np.linalg.lstsq(Bu, d[:, 1] * sw, rcond=None)[0]
        ru = d[:, 0] - B @ cu_s
        rv = d[:, 1] - B @ cv_s
        rr = np.hypot(ru, rv)
        sc = float(np.median(rr)) + 0.03
        wr = 1.0 / (1.0 + (rr / (2.2 * sc)) ** 2)
        wr = np.where(rr > max(1.0, 5.0 * sc), 0.0, wr)
        w = bw * wr
        if w.sum() <= 1e-9:
            break
    cu = np.zeros(6, float)
    cv = np.zeros(6, float)
    cu[:deg] = cu_s
    cv[:deg] = cv_s
    return cu, cv


def _eval_field(cu, cv, pos):
    x = (pos[:, 1] - 63.5) / 40.0
    y = (pos[:, 0] - 63.5) / 40.0
    B = _basis(x, y, 6)
    return B @ cu, B @ cv


def _peak_off(l, c, r):
    den = l - 2.0 * c + r
    if den >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))


def _block_field(PA, PB):
    size = 40
    half = size // 2
    hann = np.outer(np.hanning(size), np.hanning(size)).astype(float)
    hs = hann.sum()
    centers = [28, 46, 64, 82, 100]
    R = 9
    pts = []
    ds = []
    qs = []

    for cy in centers:
        y0 = cy - half
        for cx in centers:
            x0 = cx - half
            a = PA[y0:y0 + size, x0:x0 + size]
            b = PB[y0:y0 + size, x0:x0 + size]
            a = (a - (a * hann).sum() / hs) * hann
            b = (b - (b * hann).sum() / hs) * hann
            FA = np.fft.fft2(a)
            FB = np.fft.fft2(b)
            C = np.fft.fftshift(np.fft.ifft2(np.conj(FA) * FB).real)
            mid = size // 2
            S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
            iy, ix = np.unravel_index(S.argmax(), S.shape)
            if iy == 0 or ix == 0 or iy == 2 * R or ix == 2 * R:
                continue
            cval = float(S[iy, ix])
            if cval <= 0.0:
                continue
            ox = _peak_off(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1]) if 0 < ix < 2 * R else 0.0
            oy = _peak_off(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix]) if 0 < iy < 2 * R else 0.0
            dx = ix - R + ox
            dy = iy - R + oy
            q = cval / (float(np.std(S)) + 1e-9)
            pts.append((y0 + (size - 1) / 2.0, x0 + (size - 1) / 2.0))
            ds.append((dx, dy))
            qs.append(float(np.clip(q, 0.25, 6.0)))

    if len(pts) < 4:
        return np.zeros(6, float), np.zeros(6, float)
    pos = np.asarray(pts, float)
    d = np.asarray(ds, float)
    q = np.asarray(qs, float)
    rr = ((pos[:, 0] - 63.5) / 45.0) ** 2 + ((pos[:, 1] - 63.5) / 45.0) ** 2
    bw = q * np.exp(-0.5 * rr)
    return _fit_points(pos, d, bw)


def _particle_weights(pos, scale=36.0):
    x = (pos[:, 1] - 63.5) / scale
    y = (pos[:, 0] - 63.5) / scale
    return np.exp(-0.5 * (x * x + y * y))


def _match(pa, pb, cu, cv, tol, rmax):
    if len(pa) == 0 or len(pb) == 0:
        empty = np.zeros((0, 2), float)
        return empty, empty, np.zeros((0, 2), float)

    u, v = _eval_field(cu, cv, pa)
    px = pa[:, 1] + u
    py = pa[:, 0] + v

    cell = 2.5
    grid = {}
    for j in range(len(pb)):
        key = (int(pb[j, 0] // cell), int(pb[j, 1] // cell))
        grid.setdefault(key, []).append(j)

    n = len(pa)
    best_d = np.full(n, 1e18, float)
    best_j = np.full(n, -1, int)
    tol2 = tol * tol
    rr2 = rmax * rmax

    for i in range(n):
        dx0 = pa[i, 1] - 63.5
        dy0 = pa[i, 0] - 63.5
        if dx0 * dx0 + dy0 * dy0 > rr2:
            continue
        pyi = py[i]
        pxi = px[i]
        ky = int(pyi // cell)
        kx = int(pxi // cell)
        bj = -1
        bd = 1e18
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                lst = grid.get((ky + oy, kx + ox))
                if not lst:
                    continue
                for j in lst:
                    ddy = pb[j, 0] - pyi
                    ddx = pb[j, 1] - pxi
                    dd = ddy * ddy + ddx * ddx
                    if dd < bd:
                        bd = dd
                        bj = j
        if bd < tol2:
            best_d[i] = bd
            best_j[i] = bj

    cand = np.nonzero(best_j >= 0)[0]
    if cand.size == 0:
        empty = np.zeros((0, 2), float)
        return empty, empty, np.zeros((0, 2), float)

    order = cand[np.argsort(best_d[cand])]
    used = np.zeros(len(pb), bool)
    ia = []
    ib = []
    for i in order:
        j = int(best_j[i])
        if used[j]:
            continue
        used[j] = True
        ia.append(i)
        ib.append(j)

    ia = np.asarray(ia, int)
    ib = np.asarray(ib, int)
    if ia.size == 0:
        empty = np.zeros((0, 2), float)
        return empty, empty, np.zeros((0, 2), float)
    pA = pa[ia]
    pB = pb[ib]
    d = pB - pA
    return pA, pB, d


def _track(pa, pb, cu, cv):
    stages = ((2.3, 62.0), (1.6, 70.0), (1.2, 78.0))
    for tol, rmax in stages:
        pA, pB, d = _match(pa, pb, cu, cv, tol, rmax)
        if len(pA) >= 5:
            scale = 34.0 if len(pA) >= 25 else (44.0 if len(pA) >= 10 else 58.0)
            bw = _particle_weights(pA, scale)
            cu, cv = _fit_points(pA, d, bw)
    return cu, cv


def _central_mean(cu, cv):
    var = float(np.mean((np.arange(59, 69, dtype=float) - 63.5) ** 2)) / 1600.0
    u = cu[0] + (cu[3] + cu[5]) * var
    v = cv[0] + (cv[3] + cv[5]) * var
    return u, v


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    posA = _detect(PA)
    posB = _detect(PB)

    cu_ab, cv_ab = _block_field(PA, PB)
    cu_ba, cv_ba = _block_field(PB, PA)
    cu0 = 0.5 * (cu_ab - cu_ba)
    cv0 = 0.5 * (cv_ab - cv_ba)

    cu_f, cv_f = _track(posA, posB, cu0.copy(), cv0.copy())
    cu_b, cv_b = _track(posB, posA, -cu0, -cv0)

    uf, vf = _central_mean(cu_f, cv_f)
    ub, vb = _central_mean(cu_b, cv_b)

    return float(0.5 * (uf - ub)), float(0.5 * (vf - vb))
