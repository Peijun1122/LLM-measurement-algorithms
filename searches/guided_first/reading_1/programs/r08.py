import numpy as np
from scipy import ndimage as nd

_C = 63.5
_Q = 8.25 / 400.0


def _p3(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _prep(X, G):
    R = np.asarray(X, float) - np.asarray(G, float)
    return nd.gaussian_filter(R, 0.70) - nd.gaussian_filter(R, 2.9)


def _detect(F, rmax=56.0, cap=1000):
    n = F.shape[0]
    med = float(np.median(F))
    sig = 1.4826 * float(np.median(np.abs(F - med))) + 1e-9
    mx = nd.maximum_filter(F, size=3, mode='nearest')
    ys, xs = np.where((F == mx) & (F > med + 2.65 * sig))
    if len(ys) == 0:
        return np.zeros((0, 3), float)
    dd = (xs - _C) ** 2 + (ys - _C) ** 2
    ok = (dd <= rmax * rmax) & (ys >= 2) & (xs >= 2) & (ys < n - 2) & (xs < n - 2)
    ys, xs, dd = ys[ok], xs[ok], dd[ok]
    if len(ys) == 0:
        return np.zeros((0, 3), float)

    raw_score = (F[ys, xs] - med) / sig
    if len(ys) > cap:
        # Keep the nearest (wide enough for the local field) and strongest.
        r = np.sqrt(dd)
        priority = r - 2.0 * np.minimum(raw_score, 9.0)
        q = np.argsort(priority)[:cap]
        ys, xs, raw_score = ys[q], xs[q], raw_score[q]

    g = np.arange(-2, 3, dtype=float)
    gy, gx = np.meshgrid(g, g, indexing='ij')
    out = []
    for y, x, sc in zip(ys, xs, raw_score):
        y, x = int(y), int(x)
        peak = float(F[y, x])
        P = F[y - 2:y + 3, x - 2:x + 3]
        W = np.maximum(P - 0.07 * peak, 0.0)
        s = float(W.sum())
        if s <= 0.0:
            px, py = float(x), float(y)
        else:
            px = x + float((W * gx).sum() / s)
            py = y + float((W * gy).sum() / s)
        out.append((px, py, float(np.clip(sc, 0.4, 8.0))))
    return np.asarray(out, float)


def _build_pairs(PA, PB, maxd=9.3):
    if len(PA) == 0 or len(PB) == 0:
        return None
    Ax, Ay, Aw = PA[:, 0], PA[:, 1], PA[:, 2]
    Bx, By, Bw = PB[:, 0], PB[:, 1], PB[:, 2]
    o = np.argsort(By)
    Bx, By, Bw = Bx[o], By[o], Bw[o]

    xs, ys, dxs, dys, ws = [], [], [], [], []
    md2 = maxd * maxd
    for i in range(len(Ax)):
        ax, ay = float(Ax[i]), float(Ay[i])
        lo = int(np.searchsorted(By, ay - maxd, side='left'))
        hi = int(np.searchsorted(By, ay + maxd, side='right'))
        if hi <= lo:
            continue
        bx = Bx[lo:hi]
        by = By[lo:hi]
        m = np.abs(bx - ax) <= maxd
        if not np.any(m):
            continue
        bx = bx[m]
        by = by[m]
        bw = Bw[lo:hi][m]
        dx = bx - ax
        dy = by - ay
        m2 = dx * dx + dy * dy <= md2
        if not np.any(m2):
            continue
        dx = dx[m2]
        dy = dy[m2]
        w = np.sqrt(np.clip(Aw[i], 0.5, 6.0) * np.clip(bw[m2], 0.5, 6.0))
        k = len(dx)
        xs.append(np.full(k, ax))
        ys.append(np.full(k, ay))
        dxs.append(dx)
        dys.append(dy)
        ws.append(w)
    if not xs:
        return None
    return (np.concatenate(xs), np.concatenate(ys),
            np.concatenate(dxs), np.concatenate(dys),
            np.concatenate(ws))


def _make_nodes(step):
    offs = []
    m = 2 * step
    for j in (-2, -1, 0, 1, 2):
        for i in (-2, -1, 0, 1, 2):
            ox, oy = i * step, j * step
            if ox * ox + oy * oy <= (2.3 * step) ** 2:
                offs.append((float(ox), float(oy)))
    return offs


def _vote_nodes(Xs, Ys, DX, DY, W, nodes, sigsp,
                half, bw, ksig):
    if len(Xs) == 0:
        return None
    ng = len(nodes)
    out = []
    nb = max(8, int(round(2.0 * half / bw)))
    maxr = half - 0.35
    lim = 3.0 * sigsp
    lim2 = lim * lim

    for ox, oy in nodes:
        nx, ny = _C + ox, _C + oy
        ddx = Xs - nx
        ddy = Ys - ny
        r2 = ddx * ddx + ddy * ddy
        m = r2 <= lim2
        if not np.any(m):
            continue
        sp = np.exp(-r2[m] / (2.0 * sigsp * sigsp))
        ww = sp * W[m]
        dx = DX[m]
        dy = DY[m]

        ix = np.floor((dx + half) / bw).astype(int)
        iy = np.floor((dy + half) / bw).astype(int)
        v = (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb)
        v &= (dx * dx + dy * dy) <= (maxr + 0.7) ** 2
        if not np.any(v):
            continue
        ix = ix[v]
        iy = iy[v]
        wv = ww[v]
        idx = iy * nb + ix
        H = np.bincount(idx, weights=wv, minlength=nb * nb).reshape(nb, nb)
        Hs = nd.gaussian_filter(H, ksig / bw, mode='constant')
        yy, xx = np.mgrid[:nb, :nb]
        gx = (xx + 0.5) * bw - half
        gy = (yy + 0.5) * bw - half
        Hs[(gx * gx + gy * gy) > maxr * maxr] = -1.0
        j, i = np.unravel_index(np.argmax(Hs), Hs.shape)
        if Hs[j, i] <= 0.0:
            continue
        u0 = (i + 0.5) * bw - half
        v0 = (j + 0.5) * bw - half

        # Continuous mean-shift refinement of the histogram mode.
        gate = max(1.35, 2.4 * ksig)
        gate2 = gate * gate
        kk = 2.0 * ksig * ksig
        s_final = 0.0
        for _ in range(4):
            rr = (dx - u0) ** 2 + (dy - v0) ** 2
            wt = ww * np.exp(-rr / kk)
            wt[rr > gate2] = 0.0
            s = float(wt.sum())
            if s <= 1e-12:
                break
            nu = float((wt * dx).sum() / s)
            nv = float((wt * dy).sum() / s)
            s_final = s
            if abs(nu - u0) + abs(nv - v0) < 0.008:
                u0, v0 = nu, nv
                break
            u0, v0 = nu, nv
        if s_final <= 1e-12:
            continue
        if abs(u0) > 9.5 or abs(v0) > 9.5:
            continue
        out.append((ox, oy, u0, v0, s_final))

    if not out:
        return None
    return np.asarray(out, float)


def _feat(x, y):
    X = x / 20.0
    Y = y / 20.0
    return np.column_stack([np.ones(len(x)), X, Y, X * X, Y * Y, X * Y])


def _eval_field(C, x, y):
    X = np.asarray(x, float) / 20.0
    Y = np.asarray(y, float) / 20.0
    u = C[0, 0] + C[1, 0] * X + C[2, 0] * Y + \
        C[3, 0] * X * X + C[4, 0] * Y * Y + C[5, 0] * X * Y
    v = C[0, 1] + C[1, 1] * X + C[2, 1] * Y + \
        C[3, 1] * X * X + C[4, 1] * Y * Y + C[5, 1] * X * Y
    return u, v


def _fit_field(O, fsigma):
    if O is None or len(O) == 0:
        return None
    x = O[:, 0]
    y = O[:, 1]
    D = O[:, 2:4]
    mass = np.maximum(O[:, 4], 1e-6)
    r2 = x * x + y * y
    w0 = mass * np.exp(-r2 / (2.0 * fsigma * fsigma))
    if w0.sum() <= 1e-12:
        w0 = mass.copy()
    sw = float(w0.sum())
    neff = sw * sw / (float((w0 * w0).sum()) + 1e-12)

    F6 = _feat(x, y)
    if len(O) >= 8 and neff >= 7.0:
        Phi = F6
        regv = np.array([1e-9, 3e-5, 3e-5, 0.0025, 0.0025, 0.004], float)
    elif len(O) >= 3 and neff >= 2.2:
        Phi = F6[:, :3]
        regv = np.array([1e-9, 5e-5, 5e-5], float)
    else:
        C = np.zeros((6, 2), float)
        C[0] = (w0[:, None] * D).sum(axis=0) / (w0.sum() + 1e-12)
        return C

    ww = w0.copy()
    C = None
    for it in range(4):
        sw = float(ww.sum()) + 1e-12
        H = Phi.T @ (Phi * ww[:, None]) + np.diag(regv * sw + 1e-12)
        b = Phi.T @ (ww[:, None] * D)
        try:
            Cc = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            Cc = np.linalg.lstsq(H, b, rcond=None)[0]
        C = np.zeros((6, 2), float)
        C[:Cc.shape[0]] = Cc
        if it == 3:
            break
        pred = Phi @ Cc
        rn = np.hypot(D[:, 0] - pred[:, 0], D[:, 1] - pred[:, 1])
        sc = max(0.12, 1.4826 * float(np.median(rn)))
        ww = w0 / (1.0 + (rn / (2.2 * sc)) ** 2)
    return C


def _direction(Xs, Ys, DX, DY, W, nodes, step, sigsp):
    fsigma = max(10.5, 1.5 * step)

    O0 = _vote_nodes(Xs, Ys, DX, DY, W, nodes, sigsp,
                     9.6, 0.30, 0.65)
    if O0 is None or len(O0) < 2:
        return None
    C = _fit_field(O0, fsigma)
    if C is None:
        return None

    refine = ((max(6.0, 0.65 * sigsp), 4.5, 0.20, 0.50),
              (max(5.5, 0.50 * sigsp), 2.7, 0.16, 0.40))
    for sp, half, bw, ks in refine:
        pu, pv = _eval_field(C, Xs - _C, Ys - _C)
        rdx = DX - pu
        rdy = DY - pv
        Or = _vote_nodes(Xs, Ys, rdx, rdy, W, nodes, sp,
                         half, bw, ks)
        if Or is None or len(Or) < 3:
            continue
        nu, nv = _eval_field(C, Or[:, 0], Or[:, 1])
        O1 = Or.copy()
        O1[:, 2] = nu + Or[:, 2]
        O1[:, 3] = nv + Or[:, 3]
        C1 = _fit_field(O1, fsigma)
        if C1 is not None:
            C = C1

    u = float(C[0, 0] + _Q * (C[3, 0] + C[4, 0]))
    v = float(C[0, 1] + _Q * (C[3, 1] + C[4, 1]))
    return u, v


def _global_one(FA, FB):
    n = FA.shape[0]
    k = 16
    m = n - 32
    a = FA[k:k + m, k:k + m]
    b = FB[k:k + m, k:k + m]
    w = np.outer(np.hanning(m), np.hanning(m))
    am = float((a * w).sum() / (w.sum() + 1e-12))
    bm = float((b * w).sum() / (w.sum() + 1e-12))
    aa = (a - am) * w
    bb = (b - bm) * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    mid = m // 2
    R = 10
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = min(max(j, 1), 2 * R - 1)
    i = min(max(i, 1), 2 * R - 1)
    rr, cc = mid - R + j, mid - R + i
    u, v = float(cc - mid), float(rr - mid)
    if 1 <= cc < n - 1:
        u += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        v += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def _global_sym(FA, FB):
    a = _global_one(FA, FB)
    b = _global_one(FB, FA)
    return 0.5 * (a[0] - b[0]), 0.5 * (a[1] - b[1])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    FA = _prep(A, G)
    FB = _prep(B, G)

    PA = _detect(FA, 56.0, 1000)
    PB = _detect(FB, 56.0, 1000)
    if len(PA) < 5 or len(PB) < 5:
        return _global_sym(FA, FB)

    na = int((np.hypot(PA[:, 0] - _C, PA[:, 1] - _C) < 44.0).sum())
    nb = int((np.hypot(PB[:, 0] - _C, PB[:, 1] - _C) < 44.0).sum())
    dens = 0.5 * (na + nb) * 100.0 / (np.pi * 44.0 * 44.0)

    P = _build_pairs(PA, PB, 9.3)
    if P is None or len(P[0]) < 12:
        return _global_sym(FA, FB)
    Xs, Ys, DX, DY, W = P

    if dens < 1.0:
        step, sigsp = 14.0, 18.0
    elif dens < 2.5:
        step, sigsp = 12.0, 15.0
    elif dens < 6.0:
        step, sigsp = 10.0, 12.0
    elif dens < 10.0:
        step, sigsp = 8.0, 9.5
    else:
        step, sigsp = 7.0, 7.5
    nodes = _make_nodes(step)

    ab = _direction(Xs, Ys, DX, DY, W, nodes, step, sigsp)
    # Reverse direction uses the same candidate pairs with source at B.
    abx, aby = Xs + DX, Ys + DY
    ba = _direction(abx, aby, -DX, -DY, W, nodes, step, sigsp)

    if ab is None or ba is None:
        return _global_sym(FA, FB)
    return 0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1])
