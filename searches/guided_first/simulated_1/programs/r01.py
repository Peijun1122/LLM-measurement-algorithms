import numpy as np
from scipy import ndimage as nd

CX = CY = 63.5
SCALE = 32.0


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    return d - nd.gaussian_filter(d, 4.0)


def _detect(P, rmax, cap):
    S = nd.gaussian_filter(P, 0.65)
    med = np.median(S)
    sig = 1.4826 * np.median(np.abs(S - med)) + 1e-8
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    mask = (S == mx) & (S > med + 2.7 * sig)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros(0), np.zeros(0)

    rr = (xs - CX) ** 2 + (ys - CY) ** 2
    keep = (xs >= 2) & (xs <= 125) & (ys >= 2) & (ys <= 125) & (rr <= rmax * rmax)
    ys, xs = ys[keep], xs[keep]
    if len(xs) == 0:
        return np.zeros(0), np.zeros(0)

    vals = S[ys, xs]
    if len(vals) > cap:
        idx = np.argpartition(vals, -cap)[-cap:]
        ys, xs = ys[idx], xs[idx]

    px, py = [], []
    gx = np.array([-2, -1, 0, 1, 2, -2, -1, 0, 1, 2,
                   -2, -1, 0, 1, 2, -2, -1, 0, 1, 2,
                   -2, -1, 0, 1, 2], float).reshape(5, 5)
    gy = gx.T
    for y, x in zip(ys, xs):
        patch = S[y - 2:y + 3, x - 2:x + 3]
        w = np.maximum(patch, 0.0)
        sw = w.sum()
        if sw <= 1e-12:
            continue
        px.append(x + (w * gx).sum() / sw)
        py.append(y + (w * gy).sum() / sw)
    return np.asarray(px), np.asarray(py)


def _corr_cands(PA, PB):
    y, x = np.mgrid[:128, :128]
    aa = np.exp(-((x - CX) ** 2 + (y - CY) ** 2) / (2.0 * 10.0 ** 2))
    pa = np.maximum(PA, 0.0)
    pb = np.maximum(PB, 0.0)
    a = (pa - (pa * aa).sum() / aa.sum()) * aa
    b = pb - pb.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 9
    Z = C[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    mx = nd.maximum_filter(Z, size=3, mode='nearest')
    yy, xx = np.where(Z == mx)
    cands = []
    if len(xx) > 0:
        vals = Z[yy, xx]
        order = np.argsort(vals)[::-1]
        vmax = vals[order[0]]
        for k in order:
            if len(cands) >= 5:
                break
            if len(cands) > 0 and vmax > 0 and vals[k] < 0.25 * vmax:
                break
            cands.append((int(xx[k] - R), int(yy[k] - R)))
    if (0, 0) not in cands:
        cands.append((0, 0))
    return C, cands


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))


def _fallback(C):
    R = 9
    Z = C[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    py = 64 - R + j
    px = 64 - R + i
    fx = _parab(C[py, px - 1], C[py, px], C[py, px + 1])
    fy = _parab(C[py - 1, px], C[py, px], C[py + 1, px])
    return float(px - 64 + fx), float(py - 64 + fy)


def _match(ax, ay, px, py, bx, by, thr):
    na, nb = len(ax), len(bx)
    if na == 0 or nb == 0:
        return np.zeros(0, int), np.zeros(0, int)

    cell = float(max(thr, 2.0))
    grid = {}
    for j in range(nb):
        key = (int(bx[j] // cell), int(by[j] // cell))
        grid.setdefault(key, []).append(j)

    thr2 = thr * thr
    bestj = np.full(na, -1, int)
    bestd = np.full(na, thr2 + 1.0, float)

    for i in range(na):
        cx, cy = px[i], py[i]
        ix, iy = int(cx // cell), int(cy // cell)
        bd, bj = thr2, -1
        for gx in (ix - 1, ix, ix + 1):
            for gy in (iy - 1, iy, iy + 1):
                ids = grid.get((gx, gy))
                if ids is None:
                    continue
                for j in ids:
                    dx = bx[j] - cx
                    dy = by[j] - cy
                    ds = dx * dx + dy * dy
                    if ds < bd:
                        bd = ds
                        bj = j
        if bj >= 0:
            bestj[i] = bj
            bestd[i] = bd

    owner = np.full(nb, -1, int)
    od = np.full(nb, np.inf, float)
    for i, j in enumerate(bestj):
        if j >= 0 and bestd[i] < od[j]:
            od[j] = bestd[i]
            owner[j] = i

    oi, oj = [], []
    for j, i in enumerate(owner):
        if i >= 0:
            oi.append(i)
            oj.append(j)
    return np.asarray(oi, int), np.asarray(oj, int)


def _design(x, y, order):
    X = x / SCALE
    Y = y / SCALE
    one = np.ones_like(X)
    if order == 1:
        return np.column_stack((one, X, Y))
    return np.column_stack((one, X, Y, X * X, Y * Y, X * Y))


def _fit(x, y, du, dv, sw, order, c=0.5, iters=5):
    need = 3 if order == 1 else 8
    if len(x) < need:
        return None
    M = _design(x, y, order)
    base = np.maximum(sw, 1e-12)
    rob = np.ones_like(base)
    bu = bv = None
    for _ in range(iters):
        W = base * rob
        MW = M * W[:, None]
        H = M.T @ MW
        reg = 1e-5 * np.trace(H) + 1e-9
        H = H + np.eye(H.shape[0]) * reg
        try:
            bu = np.linalg.solve(H, MW.T @ du)
            bv = np.linalg.solve(H, MW.T @ dv)
        except np.linalg.LinAlgError:
            return None
        ru = du - M @ bu
        rv = dv - M @ bv
        r = np.sqrt(ru * ru + rv * rv)
        rob = 1.0 / (1.0 + (r / c) ** 2)
    return bu, bv


def _predict(bu, bv, x, y, order):
    M = _design(x, y, order)
    return M @ bu, M @ bv


def _adaptive_fit(x, y, du, dv, c):
    r2 = x * x + y * y
    sigs = (9.0, 12.0, 16.0, 22.0, 30.0, 42.0)
    s_lin = 42.0
    have_lin = False
    s_quad = None
    for s in sigs:
        w = np.exp(-r2 / (2.0 * s * s))
        sw = w.sum()
        sw2 = (w * w).sum() + 1e-20
        neff = sw * sw / sw2
        if not have_lin and neff >= 9.0:
            s_lin = s
            have_lin = True
        if s_quad is None and neff >= 20.0:
            s_quad = s

    if s_quad is not None:
        s = s_quad
        order = 2
    else:
        s = s_lin
        order = 1

    w = np.exp(-r2 / (2.0 * s * s))
    w[r2 > (2.8 * s) ** 2] = 0.0
    if w.sum() <= 1e-12:
        return None

    res = _fit(x, y, du, dv, w, order, c=c, iters=5)
    if res is None and order == 2:
        order = 1
        res = _fit(x, y, du, dv, w, order, c=c, iters=5)
    if res is None:
        return None
    return res[0], res[1], order


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    ax, ay = _detect(PA, 54.0, 800)
    bx, by = _detect(PB, 64.0, 1200)

    C, cands = _corr_cands(PA, PB)
    if len(ax) < 2 or len(bx) < 2:
        return _fallback(C)

    ra = (ax - CX) ** 2 + (ay - CY) ** 2
    near = ra <= 24.0 * 24.0
    axt, ayt = ax[near], ay[near]
    if len(axt) < 2:
        return _fallback(C)

    best_score = -1e30
    best_shift = (0, 0)
    for du0, dv0 in cands:
        ii, jj = _match(axt, ayt, axt + du0, ayt + dv0, bx, by, 2.4)
        if len(ii) < 4:
            continue
        xm = axt[ii] - CX
        ym = ayt[ii] - CY
        ddu = bx[jj] - axt[ii]
        ddv = by[jj] - ayt[ii]
        sw = np.exp(-(xm * xm + ym * ym) / (2.0 * 16.0 ** 2))
        res = _fit(xm, ym, ddu, ddv, sw, 1, c=0.60, iters=4)
        if res is None:
            continue
        ru = ddu - _design(xm, ym, 1) @ res[0]
        rv = ddv - _design(xm, ym, 1) @ res[1]
        rr = np.sqrt(ru * ru + rv * rv)
        score = float(np.sum(sw * np.exp(-(rr / 0.35) ** 2)) + 0.02 * sw.sum())
        if score > best_score:
            best_score = score
            best_shift = (du0, dv0)

    du0, dv0 = best_shift

    # Initial matching with the chosen integer correlation peak.
    sel = ra <= 32.0 * 32.0
    xs, ys = ax[sel], ay[sel]
    if len(xs) < 3:
        return _fallback(C)
    ii, jj = _match(xs, ys, xs + du0, ys + dv0, bx, by, 2.6)
    if len(ii) < 4:
        sel = ra <= 18.0 * 18.0
        xs, ys = ax[sel], ay[sel]
        ii, jj = _match(xs, ys, xs + du0, ys + dv0, bx, by, 3.0)
    if len(ii) < 4:
        return _fallback(C)

    xm = xs[ii] - CX
    ym = ys[ii] - CY
    ddu = bx[jj] - xs[ii]
    ddv = by[jj] - ys[ii]
    sw = np.exp(-(xm * xm + ym * ym) / (2.0 * 18.0 ** 2))
    res = _fit(xm, ym, ddu, ddv, sw, 1, c=0.75, iters=5)
    if res is None:
        return _fallback(C)
    bu, bv = res
    order = 1

    # Two refinement passes with predicted displacement fields.
    for rad, thr, cfit in ((42.0, 1.9, 0.55), (52.0, 1.6, 0.40)):
        sel = ra <= rad * rad
        xs, ys = ax[sel], ay[sel]
        if len(xs) < 3:
            continue
        pu, pv = _predict(bu, bv, xs - CX, ys - CY, order)
        ii, jj = _match(xs, ys, xs + pu, ys + pv, bx, by, thr)
        if len(ii) < 6:
            continue
        xm = xs[ii] - CX
        ym = ys[ii] - CY
        ddu = bx[jj] - xs[ii]
        ddv = by[jj] - ys[ii]
        af = _adaptive_fit(xm, ym, ddu, ddv, cfit)
        if af is not None:
            bu, bv, order = af

    if order == 2:
        q = 8.25 / (SCALE * SCALE)
        u = bu[0] + q * (bu[3] + bu[4])
        v = bv[0] + q * (bv[3] + bv[4])
    else:
        u = bu[0]
        v = bv[0]
    return float(u), float(v)
