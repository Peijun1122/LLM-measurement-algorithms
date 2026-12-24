import numpy as np
from scipy import ndimage as nd

CX = CY = 63.5
DELTA = np.sqrt(8.25)


def _sub3(C, ky, kx):
    vals = []
    for a in (C[ky, kx - 1:kx + 2], C[ky - 1:ky + 2, kx]):
        mn = float(a.min())
        sc = max(float(a.max()) - mn, 1e-12)
        eps = 1e-6 * sc + 1e-12
        l = np.log(np.maximum(a - mn, 0.0) + eps)
        den = float(l[0] - 2.0 * l[1] + l[2])
        if den >= -1e-12:
            vals.append(0.0)
        else:
            vals.append(float(np.clip(0.5 * (l[0] - l[2]) / den, -0.7, 0.7)))
    return vals[0], vals[1]


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    return d - nd.gaussian_filter(d, 4.0, mode='nearest')


def _fallback(PA, PB):
    yy, xx = np.mgrid[:128, :128].astype(float)
    w = np.exp(-((xx - CX) ** 2 + (yy - CY) ** 2) / (2.0 * 27.0 ** 2))
    a = PA * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(PB)).real
    )
    R = 9
    Z = C[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    ky, kx = 64 - R + int(j), 64 - R + int(i)
    fx, fy = _sub3(C, ky, kx)
    return (float(np.clip(kx - 64 + fx, -9.2, 9.2)),
            float(np.clip(ky - 64 + fy, -9.2, 9.2)))


def _detect(P, rmax, cap):
    S = nd.gaussian_filter(P, 0.55, mode='nearest')
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-9
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.where((S == mx) & (S > med + 2.45 * sig))
    if len(xs) == 0:
        return (np.zeros(0), np.zeros(0), np.zeros(0), S, 0)

    r2 = (xs - CX) ** 2 + (ys - CY) ** 2
    keep = (
        (r2 <= rmax * rmax) &
        (xs >= 5) & (xs <= 122) &
        (ys >= 5) & (ys <= 122)
    )
    xs, ys = xs[keep], ys[keep]
    raw_count = len(xs)
    if raw_count == 0:
        return (np.zeros(0), np.zeros(0), np.zeros(0), S, 0)

    z = (S[ys, xs] - med) / sig
    if len(z) > cap:
        pref = z * np.exp(-0.5 * ((xs - CX) ** 2 + (ys - CY) ** 2) / (46.0 ** 2))
        idx = np.argpartition(pref, -cap)[-cap:]
        xs, ys, z = xs[idx], ys[idx], z[idx]

    g = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    gy = g[:, None]
    px, py, amp = [], [], []
    for x, y, zi in zip(xs, ys, z):
        p = S[y - 2:y + 3, x - 2:x + 3]
        w = np.maximum(p - med, 0.0)
        sw = float(w.sum())
        if sw <= 1e-12:
            continue
        ox = float(np.clip((w * g[None, :]).sum() / sw, -0.75, 0.75))
        oy = float(np.clip((w * gy).sum() / sw, -0.75, 0.75))
        px.append(float(x) + ox)
        py.append(float(y) + oy)
        amp.append(float(zi))
    return (np.asarray(px, float), np.asarray(py, float),
            np.asarray(amp, float), S, raw_count)


def _particle_patches(S, px, py):
    n = len(px)
    if n == 0:
        return np.zeros((0, 81), float)
    oy, ox = np.mgrid[-4:5, -4:5].astype(float)
    oy = oy.ravel()
    ox = ox.ravel()
    Y = py[:, None] + oy[None, :]
    X = px[:, None] + ox[None, :]
    P = nd.map_coordinates(S, [Y, X], order=1, mode='nearest')
    W = np.exp(-(ox * ox + oy * oy) / (2.0 * 2.15 ** 2))
    W /= W.sum()
    Pm = (P * W[None, :]).sum(axis=1, keepdims=True)
    Pc = P - Pm
    norm = np.sqrt((W[None, :] * Pc * Pc).sum(axis=1, keepdims=True)) + 1e-12
    return Pc * np.sqrt(W[None, :]) / norm


def _coarse_field(PA, PB, dens):
    if dens >= 7.0:
        w = 18
    elif dens >= 3.0:
        w = 22
    else:
        w = 27
    R = 8
    wb = w + 2 * R
    M = 64
    half = (w - 1) * 0.5

    coords = []
    for dy in (-36, -24, -12, 0, 12, 24, 36):
        for dx in (-36, -24, -12, 0, 12, 24, 36):
            if dx * dx + dy * dy <= 41.0 * 41.0:
                coords.append((dx, dy))
    n = len(coords)
    Ast = np.zeros((n, M, M), float)
    Bst = np.zeros((n, M, M), float)
    hh = np.hanning(w)
    hann = np.outer(hh, hh)
    hsum = float(hann.sum()) + 1e-12

    for q, (dx, dy) in enumerate(coords):
        cx = CX + dx
        cy = CY + dy
        xa = int(round(cx - half))
        ya = int(round(cy - half))
        Ap = PA[ya:ya + w, xa:xa + w].copy()
        Ap -= float((Ap * hann).sum() / hsum)
        Ast[q, :w, :w] = Ap * hann
        Bst[q, :wb, :wb] = PB[ya - R:ya - R + wb, xa - R:xa - R + wb]

    FA = np.fft.rfft2(Ast, axes=(-2, -1))
    FB = np.fft.rfft2(Bst, axes=(-2, -1))
    C = np.fft.irfft2(np.conj(FA) * FB, s=(M, M), axes=(-2, -1))

    Z = C[:, R - 8:R + 9, R - 8:R + 9]
    flat = Z.reshape(n, -1)
    med = np.median(flat, axis=1)
    mad = 1.4826 * np.median(np.abs(flat - med[:, None]), axis=1) + 1e-12
    best = np.argmax(flat, axis=1)

    gx, gy, gu, gv, gq = [], [], [], [], []
    for q, (dx, dy) in enumerate(coords):
        j = int(best[q])
        rj, ci = j // 17, j % 17
        dv_i = rj - 8
        du_i = ci - 8
        ky = R + dv_i
        kx = R + du_i
        peak = float(C[q, ky, kx])
        zsc = (peak - med[q]) / mad[q]
        if zsc < 2.8:
            continue
        fx, fy = _sub3(C[q], ky, kx)
        uu = float(np.clip(du_i + fx, -8.8, 8.8))
        vv = float(np.clip(dv_i + fy, -8.8, 8.8))
        gx.append(CX + dx)
        gy.append(CY + dy)
        gu.append(uu)
        gv.append(vv)
        gq.append(float(np.clip(zsc / 4.0, 0.25, 3.0)))
    return (np.asarray(gx), np.asarray(gy), np.asarray(gu),
            np.asarray(gv), np.asarray(gq))


def _predict_coarse(ax, ay, gx, gy, gu, gv, gq):
    n = len(ax)
    pu = np.zeros(n)
    pv = np.zeros(n)
    if len(gx) == 0:
        return pu, pv
    d2 = (ax[:, None] - gx[None, :]) ** 2 + (ay[:, None] - gy[None, :]) ** 2
    K = min(4, len(gx))
    if K < len(gx):
        ids = np.argpartition(d2, K - 1, axis=1)[:, :K]
    else:
        ids = np.tile(np.arange(len(gx)), (n, 1))
    dd = np.take_along_axis(d2, ids, axis=1)
    ww = np.take_along_axis(np.tile(gq, (n, 1)), ids, axis=1) / ((dd + 25.0) ** 1.25)
    sw = ww.sum(axis=1) + 1e-12
    pu = (ww * np.take_along_axis(np.tile(gu, (n, 1)), ids, axis=1)).sum(axis=1) / sw
    pv = (ww * np.take_along_axis(np.tile(gv, (n, 1)), ids, axis=1)).sum(axis=1) / sw
    return np.clip(pu, -8.8, 8.8), np.clip(pv, -8.8, 8.8)


def _predict_refs(ax, ay, pu0, pv0, rx, ry, ru, rv, rq, own_ref):
    n = len(ax)
    nr = len(rx)
    pu = pu0.copy()
    pv = pv0.copy()
    if nr == 0:
        return pu, pv
    K = min(6, nr)
    d2 = (ax[:, None] - rx[None, :]) ** 2 + (ay[:, None] - ry[None, :]) ** 2
    for i in range(n):
        d = d2[i].copy()
        k0 = own_ref[i]
        if k0 >= 0:
            d[k0] = np.inf
        if K < nr:
            ids = np.argpartition(d, K - 1)[:K]
        else:
            ids = np.arange(nr)
        dd = d[ids]
        fin = np.isfinite(dd)
        if not np.any(fin):
            continue
        ids = ids[fin]
        dd = dd[fin]
        if float(dd.min()) > 38.0 ** 2:
            continue
        ww = rq[ids] / ((dd + 20.0) ** 1.35)
        sw = float(ww.sum())
        if sw <= 1e-12:
            continue
        mu = float((ww * ru[ids]).sum() / sw)
        mv = float((ww * rv[ids]).sum() / sw)
        blend = 0.72 if float(dd.min()) < 22.0 ** 2 else 0.35
        pu[i] = blend * mu + (1.0 - blend) * pu0[i]
        pv[i] = blend * mv + (1.0 - blend) * pv0[i]
    return np.clip(pu, -8.8, 8.8), np.clip(pv, -8.8, 8.8)


def _mutual_match(cost, rounds=8):
    ia, ib = [], []
    nA, nB = cost.shape
    if nA == 0 or nB == 0:
        return np.zeros(0, int), np.zeros(0, int)
    ar = np.arange(nA)
    for _ in range(rounds):
        row = np.argmin(cost, axis=1)
        rowv = cost[ar, row]
        col = np.argmin(cost, axis=0)
        ok = np.isfinite(rowv) & (col[row] == ar)
        idx = np.where(ok)[0]
        if len(idx) == 0:
            break
        jj = row[idx]
        ia.extend(idx.tolist())
        ib.extend(jj.tolist())
        cost[idx, :] = np.inf
        cost[:, jj] = np.inf
    return np.asarray(ia, int), np.asarray(ib, int)


def _match_once(ax, ay, az, bx, by, bz, pap, pbp, pu, pv, gate):
    nA, nB = len(ax), len(bx)
    if nA == 0 or nB == 0:
        return (np.zeros(0, int), np.zeros(0, int), np.zeros(0, float))
    tx = ax + pu
    ty = ay + pv
    dx = bx[None, :] - tx[:, None]
    dy = by[None, :] - ty[:, None]
    D2 = dx * dx + dy * dy
    mask = D2 <= gate * gate
    ia0, ib0 = np.where(mask)
    if len(ia0) == 0:
        return (np.zeros(0, int), np.zeros(0, int), np.zeros(0, float))

    corr = (pap[ia0] * pbp[ib0]).sum(axis=1)
    la = np.log(np.maximum(az[ia0], 0.35))
    lb = np.log(np.maximum(bz[ib0], 0.35))
    ldc = np.minimum((la - lb) ** 2, 4.0)
    pcost = 0.31 * D2[ia0, ib0] - 1.05 * corr + 0.055 * ldc

    Cm = np.full((nA, nB), np.inf, float)
    Cm[ia0, ib0] = pcost
    ia, ib = _mutual_match(Cm)
    if len(ia) == 0:
        return (ia, ib, np.zeros(0, float))
    cm = (pap[ia] * pbp[ib]).sum(axis=1)
    good = cm > -0.20
    return ia[good], ib[good], cm[good]


def _refine_lk(PA, PB, ax, ay, bx, by):
    m = len(ax)
    if m == 0:
        return (np.zeros(0), np.zeros(0), np.zeros(0))
    AL = nd.gaussian_filter(PA, 0.32, mode='nearest')
    BL = nd.gaussian_filter(PB, 0.32, mode='nearest')
    BX = np.gradient(BL, axis=1)
    BY = np.gradient(BL, axis=0)

    oy, ox = np.mgrid[-3:4, -3:4].astype(float)
    oy = oy.ravel()
    ox = ox.ravel()
    W = np.exp(-(ox * ox + oy * oy) / (2.0 * 1.35 ** 2))
    W /= W.sum()

    AY = ay[:, None] + oy[None, :]
    AX = ax[:, None] + ox[None, :]
    Ap = nd.map_coordinates(AL, [AY, AX], order=3, mode='nearest').reshape(m, 49)

    u = (bx - ax).copy()
    v = (by - ay).copy()
    u0, v0 = u.copy(), v.copy()

    for _ in range(2):
        Y = (ay + v)[:, None] + oy[None, :]
        X = (ax + u)[:, None] + ox[None, :]
        Bp = nd.map_coordinates(BL, [Y, X], order=3, mode='nearest').reshape(m, 49)
        gx = nd.map_coordinates(BX, [Y, X], order=3, mode='nearest').reshape(m, 49)
        gy = nd.map_coordinates(BY, [Y, X], order=3, mode='nearest').reshape(m, 49)
        r = Bp - Ap

        hxx = (W[None, :] * gx * gx).sum(axis=1)
        hxy = (W[None, :] * gx * gy).sum(axis=1)
        hyy = (W[None, :] * gy * gy).sum(axis=1)
        rx = (W[None, :] * gx * r).sum(axis=1)
        ry = (W[None, :] * gy * r).sum(axis=1)

        lam = 0.008 * (hxx + hyy) + 1e-10
        hxx = hxx + lam
        hyy = hyy + lam
        det = hxx * hyy - hxy * hxy
        det = np.where(np.abs(det) > 1e-15, det, 1e-15)
        du = np.clip((-rx * hyy + ry * hxy) / det, -0.55, 0.55)
        dv = np.clip((rx * hxy - ry * hxx) / det, -0.55, 0.55)
        du = np.where(np.isfinite(du), du, 0.0)
        dv = np.where(np.isfinite(dv), dv, 0.0)
        u += du
        v += dv

    Y = (ay + v)[:, None] + oy[None, :]
    X = (ax + u)[:, None] + ox[None, :]
    Bp = nd.map_coordinates(BL, [Y, X], order=3, mode='nearest').reshape(m, 49)
    Am = (W[None, :] * Ap).sum(axis=1, keepdims=True)
    Bm = (W[None, :] * Bp).sum(axis=1, keepdims=True)
    Ac = Ap - Am
    Bc = Bp - Bm
    va = (W[None, :] * Ac * Ac).sum(axis=1)
    vb = (W[None, :] * Bc * Bc).sum(axis=1)
    corr = (W[None, :] * Ac * Bc).sum(axis=1) / (np.sqrt(va * vb) + 1e-12)
    jump = np.sqrt((u - u0) ** 2 + (v - v0) ** 2)
    return u, v, np.where(np.isfinite(corr), corr, -1.0), jump


def _wmed(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    tot = float(cw[-1]) if len(cw) else 0.0
    if tot <= 1e-12:
        return float(np.median(x))
    k = int(np.searchsorted(cw, 0.5 * tot))
    k = min(max(k, 0), len(x) - 1)
    return float(x[o[k]])


def _fit_poly(x, y, u, v, q, qx, qy, s, order):
    n = len(x)
    dx = x - qx
    dy = y - qy
    r2 = dx * dx + dy * dy
    base = q * np.exp(-0.5 * r2 / (s * s))
    sw = float(base.sum())
    sw2 = float((base * base).sum()) + 1e-20
    neff = sw * sw / sw2
    cnt = int(np.sum(r2 <= (2.2 * s) ** 2))
    if order == 1:
        if neff < 6.0 or cnt < 5 or n < 5:
            return None
        zx = dx / s
        zy = dy / s
        M = np.column_stack((np.ones(n), zx, zy))
    else:
        if neff < 11.0 or cnt < 9 or n < 9:
            return None
        zx = dx / s
        zy = dy / s
        M = np.column_stack((np.ones(n), zx, zy, zx * zx, zx * zy, zy * zy))
    k = M.shape[1]

    mu = _wmed(u, base)
    mv = _wmed(v, base)
    rr = np.sqrt((u - mu) ** 2 + (v - mv) ** 2)
    mr = _wmed(rr, base)
    mad = 1.4826 * _wmed(np.abs(rr - mr), base)
    c = float(np.clip(2.5 * mad, 0.75, 2.5))
    rob = 1.0 / (1.0 + (rr / c) ** 2)

    bu = bv = None
    w = base * rob
    for it in range(3):
        w = base * rob
        swr = float(w.sum())
        if swr <= 1e-12:
            return None
        H = M.T @ (M * w[:, None])
        tr = max(float(np.trace(H)), 1e-12)
        H[np.diag_indices(k)] += 1e-8 * tr + 1e-12
        if order == 2:
            H[3, 3] += 2e-5 * swr
            H[4, 4] += 2e-5 * swr
            H[5, 5] += 2e-5 * swr
        rhs = np.column_stack((M.T @ (w * u), M.T @ (w * v)))
        try:
            cf = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return None
        bu, bv = cf[:, 0], cf[:, 1]
        ru = u - M @ bu
        rv = v - M @ bv
        rr = np.sqrt(ru * ru + rv * rv)
        if it < 2:
            med_r = _wmed(rr, w)
            madr = 1.4826 * _wmed(np.abs(rr - med_r), w)
            c = float(np.clip(2.3 * madr, 0.65, 2.3))
            rob = 1.0 / (1.0 + (rr / c) ** 2)

    w = base * rob
    swr = float(w.sum())
    if swr <= 1e-12:
        return None
    H = M.T @ (M * w[:, None])
    tr = max(float(np.trace(H)), 1e-12)
    H[np.diag_indices(k)] += 1e-8 * tr + 1e-12
    if order == 2:
        H[3, 3] += 2e-5 * swr
        H[4, 4] += 2e-5 * swr
        H[5, 5] += 2e-5 * swr
    rhs = np.column_stack((M.T @ (w * u), M.T @ (w * v)))
    try:
        cf = np.linalg.solve(H, rhs)
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    bu, bv = cf[:, 0], cf[:, 1]
    ru = u - M @ bu
    rv = v - M @ bv
    if not (np.all(np.isfinite(bu)) and np.all(np.isfinite(bv))):
        return None
    return {
        'bu': bu, 'bv': bv, 'M': M, 'Hinv': Hinv, 'w': w,
        'rob': rob, 'ru': ru, 'rv': rv, 'neff': neff, 's': s,
        'order': order, 'base': base
    }


def _cv_score(fit, x, y, q):
    M = fit['M']
    w = fit['w']
    Hinv = fit['Hinv']
    h = np.einsum('ij,jk,ik->i', M, Hinv, M) * w
    h = np.clip(h, 0.0, 0.92)
    den = np.maximum(1.0 - h, 0.08)
    ru = fit['ru'] / den
    rv = fit['rv'] / den
    r2 = (x - 0.0) ** 2 + (y - 0.0) ** 2
    cw = q * fit['rob'] * np.exp(-0.5 * r2 / (19.0 ** 2))
    sw = float(cw.sum())
    if sw <= 1e-12:
        cw = q * fit['rob']
        sw = float(cw.sum()) + 1e-20
    return float((cw * (ru * ru + rv * rv)).sum() / sw)


def _coarse_center(gx, gy, gu, gv, gq):
    if len(gx) == 0:
        return 0.0, 0.0
    d2 = gx * gx + gy * gy
    K = min(4, len(gx))
    ids = np.argsort(d2)[:K]
    w = gq[ids] / ((d2[ids] + 25.0) ** 1.25)
    sw = float(w.sum()) + 1e-12
    return (float((w * gu[ids]).sum() / sw),
            float((w * gv[ids]).sum() / sw))


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    ax, ay, az, SA, cntA = _detect(PA, 45.0, 340)
    bx, by, bz, SB, cntB = _detect(PB, 56.0, 500)
    if len(ax) < 4 or len(bx) < 4:
        return _fallback(PA, PB)

    dens = 100.0 * cntA / (np.pi * 45.0 * 45.0)
    gx, gy, gu, gv, gq = _coarse_field(PA, PB, dens)
    if len(gx) < 2:
        return _fallback(PA, PB)
    pu, pv = _predict_coarse(ax, ay, gx, gy, gu, gv, gq)

    pap = _particle_patches(SA, ax, ay)
    pbp = _particle_patches(SB, bx, by)

    ia, ib, cm = _match_once(ax, ay, az, bx, by, bz, pap, pbp, pu, pv, 4.1)
    if len(ia) < 4:
        return _fallback(PA, PB)

    own_ref = np.full(len(ax), -1, int)
    for r, i0 in enumerate(ia):
        own_ref[i0] = r
    Rq = np.clip(cm, 0.15, 1.0)
    Rx, Ry = ax[ia], ay[ia]
    Ru, Rv = bx[ib] - Rx, by[ib] - Ry
    pu2, pv2 = _predict_refs(ax, ay, pu, pv, Rx, Ry, Ru, Rv, Rq, own_ref)

    ia2, ib2, cm2 = _match_once(ax, ay, az, bx, by, bz, pap, pbp, pu2, pv2, 2.6)
    if len(ia2) >= max(5, len(ia) // 2):
        ia, ib, cm = ia2, ib2, cm2

    own_ref[:] = -1
    for r, i0 in enumerate(ia):
        own_ref[i0] = r
    Rx, Ry = ax[ia], ay[ia]
    Ru, Rv = bx[ib] - Rx, by[ib] - Ry
    Rq = np.clip(cm, 0.15, 1.0)
    pu3, pv3 = _predict_refs(ax, ay, pu, pv, Rx, Ry, Ru, Rv, Rq, own_ref)
    ia3, ib3, cm3 = _match_once(ax, ay, az, bx, by, bz, pap, pbp, pu3, pv3, 2.0)
    if len(ia3) >= max(5, len(ia) // 2):
        ia, ib, cm = ia3, ib3, cm3

    if len(ia) < 5:
        return _fallback(PA, PB)

    u, v, cf, jump = _refine_lk(PA, PB, ax[ia], ay[ia], bx[ib], by[ib])
    medz = float(np.median(az)) + 1e-9
    ampf = np.clip(np.minimum(az[ia], bz[ib]) / medz, 0.25, 2.5)
    jpen = np.exp(-0.5 * (jump / 0.85) ** 2)

    good = (
        np.isfinite(u + v + cf + cm + jump) &
        (cf > 0.10) & (cm > -0.02) & (jump < 1.35) &
        (np.abs(u) <= 9.3) & (np.abs(v) <= 9.3)
    )
    if int(good.sum()) < 6:
        good = (
            np.isfinite(u + v + cf + cm + jump) &
            (cf > 0.02) & (jump < 2.0) &
            (np.abs(u) <= 9.5) & (np.abs(v) <= 9.5)
        )
    if int(good.sum()) < 5:
        uc, vc = _coarse_center(gx, gy, gu, gv, gq)
        return float(np.clip(uc, -9.5, 9.5)), float(np.clip(vc, -9.5, 9.5))

    Xp = ax[ia][good] - CX
    Yp = ay[ia][good] - CY
    U = u[good]
    V = v[good]
    Q = (
        np.clip(cf[good], 0.0, 1.0) ** 1.15 *
        np.clip(cm[good], 0.0, 1.0) ** 0.55 *
        ampf[good] ** 0.40 *
        jpen[good]
    )
    okq = np.isfinite(Q) & (Q > 1e-6)
    Xp, Yp, U, V, Q = Xp[okq], Yp[okq], U[okq], V[okq], Q[okq]
    if len(Xp) < 5:
        uc, vc = _coarse_center(gx, gy, gu, gv, gq)
        return float(np.clip(uc, -9.5, 9.5)), float(np.clip(vc, -9.5, 9.5))

    cands = (7.0, 9.0, 11.5, 14.5, 18.5, 23.5, 30.0, 38.0, 48.0)
    best = None
    best_score = np.inf
    best_fit = None
    for order in (1, 2):
        for s in cands:
            f = _fit_poly(Xp, Yp, U, V, Q, 0.0, 0.0, s, order)
            if f is None:
                continue
            sc = _cv_score(f, Xp, Yp, Q)
            if np.isfinite(sc) and sc < best_score:
                best_score = sc
                best = (s, order)
                best_fit = f

    if best is None or best_fit is None:
        f = _fit_poly(Xp, Yp, U, V, Q, 0.0, 0.0, 58.0, 1)
        if f is None:
            uc, vc = _coarse_center(gx, gy, gu, gv, gq)
            return float(np.clip(uc, -9.5, 9.5)), float(np.clip(vc, -9.5, 9.5))
        return (float(np.clip(f['bu'][0], -9.5, 9.5)),
                float(np.clip(f['bv'][0], -9.5, 9.5)))

    s_opt, ord_opt = best
    vals_u, vals_v = [], []
    for oxq in (-DELTA, DELTA):
        for oyq in (-DELTA, DELTA):
            fc = _fit_poly(Xp, Yp, U, V, Q, oxq, oyq, s_opt, ord_opt)
            if fc is not None and np.isfinite(fc['bu'][0] + fc['bv'][0]):
                vals_u.append(float(fc['bu'][0]))
                vals_v.append(float(fc['bv'][0]))
    if len(vals_u) >= 3:
        u0 = float(np.mean(vals_u))
        v0 = float(np.mean(vals_v))
    else:
        u0 = float(best_fit['bu'][0])
        v0 = float(best_fit['bv'][0])
        if ord_opt == 2:
            fac = 8.25 / (s_opt * s_opt)
            u0 += float((best_fit['bu'][3] + best_fit['bu'][5]) * fac)
            v0 += float((best_fit['bv'][3] + best_fit['bv'][5]) * fac)

    if not (np.isfinite(u0) and np.isfinite(v0)):
        uc, vc = _coarse_center(gx, gy, gu, gv, gq)
        return float(np.clip(uc, -9.5, 9.5)), float(np.clip(vc, -9.5, 9.5))
    return float(np.clip(u0, -9.5, 9.5)), float(np.clip(v0, -9.5, 9.5))
