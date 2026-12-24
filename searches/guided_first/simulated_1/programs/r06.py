import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

CEN = 63.5
CAP = 225

_oy, _ox = np.mgrid[-4:5, -4:5].astype(float)
_g = np.exp(-(_ox * _ox + _oy * _oy) / (2.0 * 1.75 ** 2))
WG = _g / _g.sum()


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    return nd.gaussian_filter(d, 0.55) - nd.gaussian_filter(d, 4.0)


def _off3(l, m, r):
    if l <= 0.0 or m <= 0.0 or r <= 0.0:
        return 0.0
    ll, lm, lr = np.log(l), np.log(m), np.log(r)
    den = 2.0 * lm - ll - lr
    if den <= 1e-12:
        return 0.0
    return float(np.clip(0.5 * (lr - ll) / den, -0.7, 0.7))


def _fallback(PA, PB):
    yy, xx = np.mgrid[:128, :128].astype(float)
    w = np.exp(-((xx - CEN) ** 2 + (yy - CEN) ** 2) / (2.0 * 22.0 ** 2))
    a = PA * w
    b = PB - PB.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 9
    Z = C[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    ky, kx = 64 - R + int(j), 64 - R + int(i)
    ax = C[ky, kx - 1:kx + 2]
    ay = C[ky - 1:ky + 2, kx]
    mnx, mny = float(ax.min()), float(ay.min())
    ex = max(float(ax.max() - mnx), 1e-9) * 1e-6 + 1e-12
    ey = max(float(ay.max() - mny), 1e-9) * 1e-6 + 1e-12
    fx = _off3(float(ax[0] - mnx + ex), float(ax[1] - mnx + ex), float(ax[2] - mnx + ex))
    fy = _off3(float(ay[0] - mny + ey), float(ay[1] - mny + ey), float(ay[2] - mny + ey))
    return float(kx - 64 + fx), float(ky - 64 + fy)


def _coarse_field(PA, PB):
    w = 24
    h = 12
    R = 8
    wb = w + 2 * R
    M = 64
    vals = (-40, -20, 0, 20, 40)
    coords = []
    for dy in vals:
        for dx in vals:
            if dx * dx + dy * dy <= 43.0 * 43.0:
                coords.append((dx, dy))
    n = len(coords)
    Ast = np.zeros((n, M, M), float)
    Bst = np.zeros((n, M, M), float)
    hh = np.hanning(w)
    hann = np.outer(hh, hh)

    for q, (dx, dy) in enumerate(coords):
        xa = 64 + dx - h
        ya = 64 + dy - h
        Ap = PA[ya:ya + w, xa:xa + w].copy()
        Ap -= Ap.mean()
        Ap -= float((Ap * hann).sum() / (hann.sum() + 1e-12))
        Ast[q, :w, :w] = Ap * hann
        xb = xa - R
        yb = ya - R
        Bst[q, :wb, :wb] = PB[yb:yb + wb, xb:xb + wb]

    FA = np.fft.fft2(Ast, axes=(-2, -1))
    FB = np.fft.fft2(Bst, axes=(-2, -1))
    C = np.fft.ifft2(np.conj(FA) * FB, axes=(-2, -1)).real

    Z = C[:, 1:18, 1:18]
    flat = Z.reshape(n, -1)
    idx = np.argmax(flat, axis=1)
    med = np.median(flat, axis=1)
    mad = 1.4826 * np.median(np.abs(flat - med[:, None]), axis=1) + 1e-12

    gx, gy, uu, vv, qq = [], [], [], [], []
    for q, (dx, dy) in enumerate(coords):
        j = int(idx[q])
        rj, ci = j // 17, j % 17
        dv_i, du_i = rj - 8, ci - 8
        ky, kx = R + dv_i, R + du_i
        peak = float(C[q, ky, kx])
        zsc = (peak - med[q]) / mad[q]
        ax = C[q, ky, kx - 1:kx + 2]
        ay = C[q, ky - 1:ky + 2, kx]
        mnx, mny = float(ax.min()), float(ay.min())
        ex = max(float(ax.max() - mnx), 1e-9) * 1e-6 + 1e-12
        ey = max(float(ay.max() - mny), 1e-9) * 1e-6 + 1e-12
        fx = _off3(float(ax[0] - mnx + ex), float(ax[1] - mnx + ex), float(ax[2] - mnx + ex))
        fy = _off3(float(ay[0] - mny + ey), float(ay[1] - mny + ey), float(ay[2] - mny + ey))
        u = float(np.clip(du_i + fx, -8.7, 8.7))
        v = float(np.clip(dv_i + fy, -8.7, 8.7))
        qsc = float(np.clip(zsc / 5.0, 0.10, 2.5))
        gx.append(64.0 + dx - 0.5)
        gy.append(64.0 + dy - 0.5)
        uu.append(u)
        vv.append(v)
        qq.append(qsc)

    return (np.asarray(gx), np.asarray(gy), np.asarray(uu),
            np.asarray(vv), np.asarray(qq))


def _detect(PA):
    S = nd.gaussian_filter(PA, 0.45)
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-9
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.where((S == mx) & (S > med + 2.45 * sig))
    if len(xs) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0)
    rr = (xs - CEN) ** 2 + (ys - CEN) ** 2
    keep = (
        (rr <= 42.5 ** 2) &
        (xs >= 21) & (xs <= 106) &
        (ys >= 21) & (ys <= 106)
    )
    xs, ys = xs[keep], ys[keep]
    if len(xs) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0)
    z = (S[ys, xs] - med) / sig
    if len(xs) > CAP:
        idx = np.argpartition(z, -CAP)[-CAP:]
        xs, ys, z = xs[idx], ys[idx], z[idx]
    return xs.astype(int), ys.astype(int), z.astype(float), S


def _match_particle(PA, PB, PBx, PBy, ix, iy, pu, pv):
    h = 4
    Patch = PA[iy - h:iy + h + 1, ix - h:ix + h + 1]
    if Patch.shape != (9, 9):
        return None
    mp = float(np.sum(WG * Patch))
    CP = Patch - mp
    nrmp = float(np.sqrt(np.sum(WG * CP * CP)))
    if nrmp <= 1e-8:
        return None

    bu, bv = int(np.rint(pu)), int(np.rint(pv))
    sr = 3
    y0 = iy + bv - sr - h
    x0 = ix + bu - sr - h
    if y0 < 0 or x0 < 0 or y0 + 15 > 128 or x0 + 15 > 128:
        return None
    reg = PB[y0:y0 + 15, x0:x0 + 15]
    win = sliding_window_view(reg, (9, 9))
    mq = np.einsum('ijab,ab->ij', win, WG)
    sq = np.einsum('ijab,ab->ij', win * win, WG)
    num = np.einsum('ijab,ab->ij', win, WG * CP)
    varq = np.maximum(sq - mq * mq, 0.0)
    corr = num / (nrmp * np.sqrt(varq + 1e-12) + 1e-11)
    jj, ii = np.unravel_index(np.argmax(corr), corr.shape)
    cb = float(corr[jj, ii])
    if cb < 0.04 or not np.isfinite(cb):
        return None

    fx = fy = 0.0
    if 0 < ii < 6:
        v3 = corr[jj, ii - 1:ii + 2]
        mn = float(v3.min())
        eps = max(float(v3.max() - mn), 1e-9) * 1e-6 + 1e-12
        fx = _off3(float(v3[0] - mn + eps), float(v3[1] - mn + eps),
                   float(v3[2] - mn + eps))
    if 0 < jj < 6:
        v3 = corr[jj - 1:jj + 2, ii]
        mn = float(v3.min())
        eps = max(float(v3.max() - mn), 1e-9) * 1e-6 + 1e-12
        fy = _off3(float(v3[0] - mn + eps), float(v3[1] - mn + eps),
                   float(v3[2] - mn + eps))

    u = bu - sr + ii + fx
    v = bv - sr + jj + fy
    Y = iy + _oy
    X = ix + _ox
    ones = np.ones(81, float)

    for _ in range(2):
        cy = Y + v
        cx = X + u
        Bw = nd.map_coordinates(PB, [cy, cx], order=3, mode='nearest')
        gx = nd.map_coordinates(PBx, [cy, cx], order=3, mode='nearest')
        gy = nd.map_coordinates(PBy, [cy, cx], order=3, mode='nearest')
        r = (Bw - Patch).ravel()
        scale = max(2.0 * float(np.median(np.abs(r))), 1e-6)
        rw = WG / (1.0 + (r.reshape(9, 9) / scale) ** 2)
        ww = rw.ravel()
        J = np.column_stack((ones, gx.ravel(), gy.ravel()))
        H = J.T @ (J * ww[:, None])
        tr = max(float(np.trace(H)), 1e-12)
        H += np.eye(3) * (1e-6 * tr + 1e-12)
        rhs = J.T @ (ww * r)
        try:
            sol = np.linalg.solve(H, -rhs)
        except np.linalg.LinAlgError:
            break
        du = float(np.clip(sol[1], -0.85, 0.85))
        dv = float(np.clip(sol[2], -0.85, 0.85))
        if not np.isfinite(du + dv):
            break
        u += du
        v += dv
        if abs(du) + abs(dv) < 0.015:
            break

    cy = Y + v
    cx = X + u
    if cy.min() < 0 or cy.max() > 127 or cx.min() < 0 or cx.max() > 127:
        return None
    Bw = nd.map_coordinates(PB, [cy, cx], order=3, mode='nearest')
    mb = float(np.sum(WG * Bw))
    CB = Bw - mb
    nrmb = float(np.sqrt(np.sum(WG * CB * CB)))
    if nrmb <= 1e-8:
        return None
    cf = float(np.sum(WG * CP * CB) / (nrmp * nrmb + 1e-12))
    if not np.isfinite(cf) or cf < 0.10:
        return None
    if abs(u) > 9.3 or abs(v) > 9.3:
        return None
    return float(u), float(v), cf


def _fit_poly(X, Y, U, V, q, s, degree):
    r2 = X * X + Y * Y
    base = q * np.exp(-r2 / (2.0 * s * s))
    if degree == 1:
        Bm = np.column_stack((np.ones_like(X), X / s, Y / s))
    else:
        zx, zy = X / s, Y / s
        Bm = np.column_stack((np.ones_like(X), zx, zy, zx * zx, zx * zy, zy * zy))
    rob = np.ones_like(base)
    bu = bv = None
    for it in range(5):
        w = base * rob
        sw = float(w.sum())
        if sw <= 1e-12:
            return None
        H = Bm.T @ (Bm * w[:, None])
        tr = max(float(np.trace(H)), 1e-12)
        H += np.eye(H.shape[0]) * (1e-5 * tr / H.shape[0] + 1e-12)
        rhs = np.column_stack((Bm.T @ (w * U), Bm.T @ (w * V)))
        try:
            cf = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return None
        bu, bv = cf[:, 0], cf[:, 1]
        ru = U - Bm @ bu
        rv = V - Bm @ bv
        rr = np.sqrt(ru * ru + rv * rv)
        c = 0.65 if it == 0 else (0.40 if it == 1 else 0.28)
        rob = 1.0 / (1.0 + (rr / c) ** 2)
    if not np.all(np.isfinite(bu)) or not np.all(np.isfinite(bv)):
        return None
    return bu, bv


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)
    PBy, PBx = np.gradient(PB)

    xs, ys, z, _ = _detect(PA)
    if len(xs) < 3:
        return _fallback(PA, PB)

    gx, gy, gu, gv, gq = _coarse_field(PA, PB)

    U, V, Q, PX, PY = [], [], [], [], []
    for ix, iy, zi in zip(xs, ys, z):
        d2 = (gx - ix) ** 2 + (gy - iy) ** 2
        order = np.argsort(d2)[:4]
        ww = gq[order] / (d2[order] + 18.0) ** 1.5
        sw = float(ww.sum())
        if sw <= 1e-12:
            pu, pv = 0.0, 0.0
        else:
            pu = float(np.sum(ww * gu[order]) / sw)
            pv = float(np.sum(ww * gv[order]) / sw)
        pu = float(np.clip(pu, -8.5, 8.5))
        pv = float(np.clip(pv, -8.5, 8.5))

        res = _match_particle(PA, PB, PBx, PBy, int(ix), int(iy), pu, pv)
        if res is None:
            continue
        u, v, cf = res
        q = (max(min(cf, 1.0), 0.0) ** 2) * float(np.clip(zi / 3.0, 0.35, 2.0))
        if q <= 1e-5:
            continue
        PX.append(ix - CEN)
        PY.append(iy - CEN)
        U.append(u)
        V.append(v)
        Q.append(q)

    if len(U) < 5:
        return _fallback(PA, PB)

    X = np.asarray(PX, float)
    Y = np.asarray(PY, float)
    U = np.asarray(U, float)
    V = np.asarray(V, float)
    Q = np.asarray(Q, float)
    good = np.isfinite(X + Y + U + V + Q) & (Q > 0)
    X, Y, U, V, Q = X[good], Y[good], U[good], V[good], Q[good]
    if len(U) < 5:
        return _fallback(PA, PB)

    r2 = X * X + Y * Y
    chosen = None
    for s in (9.0, 11.0, 14.0, 18.0, 23.0, 29.0, 37.0, 46.0):
        wt = Q * np.exp(-r2 / (2.0 * s * s))
        sw = float(wt.sum())
        sw2 = float((wt * wt).sum()) + 1e-20
        neff = sw * sw / sw2
        cnt = int(np.sum(r2 <= (1.6 * s) ** 2))
        if neff >= 13.0 and cnt >= 7:
            chosen = (s, 2)
            break

    if chosen is None:
        for s in (9.0, 12.0, 16.0, 21.0, 27.0, 35.0, 45.0, 55.0):
            wt = Q * np.exp(-r2 / (2.0 * s * s))
            sw = float(wt.sum())
            sw2 = float((wt * wt).sum()) + 1e-20
            neff = sw * sw / sw2
            if neff >= 6.0:
                chosen = (s, 1)
                break

    if chosen is None:
        s, degree = 55.0, 1
    else:
        s, degree = chosen

    fit = _fit_poly(X, Y, U, V, Q, s, degree)
    if fit is None and degree == 2:
        degree = 1
        fit = _fit_poly(X, Y, U, V, Q, s, 1)
    if fit is None:
        return _fallback(PA, PB)

    bu, bv = fit
    if degree == 2:
        corr = 8.25 - 2.2
        u = float(bu[0] + corr * (bu[3] + bu[5]) / (s * s))
        v = float(bv[0] + corr * (bv[3] + bv[5]) / (s * s))
    else:
        u, v = float(bu[0]), float(bv[0])

    if not np.isfinite(u + v):
        return _fallback(PA, PB)
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
