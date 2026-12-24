import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.55, 0.55))


def _prep(I, G):
    H = np.asarray(I, float) - np.asarray(G, float)
    return (nd.gaussian_filter(H, 0.75, mode='nearest')
            - nd.gaussian_filter(H, 3.0, mode='nearest'))


def _search(Q, t, W):
    sw = sliding_window_view(Q, (W, W))
    return np.tensordot(sw, t, axes=([2, 3], [0, 1]))


def _measure(Aw, Bw, W, R, sig2, sigma_px, offsets):
    n = Aw.shape[0]
    h = W // 2
    L = W + 2 * R
    S = 2 * R + 1
    N2 = float(W * W)
    reg = 0.12 * N2 * sig2 + 1e-9

    ma = nd.uniform_filter(Aw, W, mode='nearest')
    va = np.maximum(nd.uniform_filter(Aw * Aw, W, mode='nearest') - ma * ma, 0.0) * N2
    mb = nd.uniform_filter(Bw, W, mode='nearest')
    vb = np.maximum(nd.uniform_filter(Bw * Bw, W, mode='nearest') - mb * mb, 0.0) * N2

    xs, ys, us, vs, ws = [], [], [], [], []
    c0 = 64.0
    for oy in offsets:
        for ox in offsets:
            cy = int(round(c0 + oy))
            cx = int(round(c0 + ox))
            sy = cy - h - R
            sx = cx - h - R
            if sy < 0 or sx < 0 or sy + L > n or sx + L > n:
                continue

            TA = Aw[cy - h:cy + h + 1, cx - h:cx + h + 1]
            TB = Bw[cy - h:cy + h + 1, cx - h:cx + h + 1]
            tA = TA - TA.mean()
            tB = TB - TB.mean()
            saA = float(np.sum(tA * tA))
            saB = float(np.sum(tB * tB))
            if saA <= 1e-12 or saB <= 1e-12:
                continue

            QA = Aw[sy:sy + L, sx:sx + L]
            QB = Bw[sy:sy + L, sx:sx + L]
            numF = _search(QB, tA, W)
            numR = _search(QA, tB, W)

            vBs = vb[cy - R:cy + R + 1, cx - R:cx + R + 1]
            vAs = va[cy - R:cy + R + 1, cx - R:cx + R + 1]
            CF = numF / (np.sqrt((saA + reg) * (vBs + reg)) + 1e-12)
            CR = numR / (np.sqrt((saB + reg) * (vAs + reg)) + 1e-12)
            C = CF + CR[::-1, ::-1]

            j, i = np.unravel_index(np.argmax(C), C.shape)
            pk = float(C[j, i])
            qv = pk - float(np.median(C))
            if qv < 0.14:
                continue

            edge = (j == 0 or j == S - 1 or i == 0 or i == S - 1)
            if edge:
                dx = dy = 0.0
            else:
                dx = _p3(float(C[j, i - 1]), pk, float(C[j, i + 1]))
                dy = _p3(float(C[j - 1, i]), pk, float(C[j + 1, i]))
            u = float(i - R + dx)
            v = float(j - R + dy)

            s4A = float(np.sum((tA * tA) ** 2))
            s4B = float(np.sum((tB * tB) ** 2))
            neA = saA * saA / (s4A + 1e-20)
            neB = saB * saB / (s4B + 1e-20)
            nf = float(np.clip(min(neA, neB) / 18.0, 0.12, 2.5))

            rr2 = (cx - 63.5) ** 2 + (cy - 63.5) ** 2
            spatial = float(np.exp(-rr2 / (2.0 * sigma_px * sigma_px)))
            wt = qv * qv * nf * spatial
            if edge:
                wt *= 0.25
            if wt <= 0.0:
                continue

            xs.append((cx - 63.5) / 10.0)
            ys.append((cy - 63.5) / 10.0)
            us.append(u)
            vs.append(v)
            ws.append(wt)

    if not xs:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0)
    return (np.asarray(xs), np.asarray(ys), np.asarray(us),
            np.asarray(vs), np.asarray(ws))


def _fit_res(x, y, us, vs, base, W):
    outu = np.zeros(6)
    outv = np.zeros(6)
    if len(x) == 0:
        return outu, outv
    good = base > 1e-12
    if np.count_nonzero(good) == 0:
        return outu, outv
    x, y, us, vs, base = x[good], y[good], us[good], vs[good], base[good]
    n = len(x)
    delta = (W * W - 1.0) / 1200.0
    D = np.column_stack([np.ones(n), x, y, x * x + delta, x * y, y * y + delta])
    if n >= 8:
        idx = [0, 1, 2, 3, 4, 5]
    elif n >= 4:
        idx = [0, 1, 2]
    else:
        idx = [0]
    Ds = D[:, idx]
    k = Ds.shape[1]
    w = base / (float(np.max(base)) + 1e-30)
    cu = np.zeros(k)
    cv = np.zeros(k)
    for it in range(3):
        H = Ds.T @ (Ds * w[:, None])
        tr = max(float(np.trace(H)), 1e-12)
        H += np.eye(k) * (1e-5 * tr / k + 1e-12)
        rhs = Ds.T @ (w[:, None] * np.column_stack([us, vs]))
        try:
            cf = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            cf = np.linalg.lstsq(H, rhs, rcond=None)[0]
        cu, cv = cf[:, 0], cf[:, 1]
        if it < 2 and n > k:
            res = np.hypot(us - Ds @ cu, vs - Ds @ cv)
            delta_r = max(0.45, 2.5 * float(np.median(res)))
            w = (base / (float(np.max(base)) + 1e-30)) * np.minimum(
                1.0, delta_r / (res + 1e-9)
            )
    for j, ci in enumerate(idx):
        outu[ci] = cu[j]
        outv[ci] = cv[j]
    return outu, outv


def _poly_eval(pu, pv, x, y):
    X = (x - 63.5) / 10.0
    Y = (y - 63.5) / 10.0
    u = pu[0] + pu[1] * X + pu[2] * Y + pu[3] * X * X + pu[4] * X * Y + pu[5] * Y * Y
    v = pv[0] + pv[1] * X + pv[2] * Y + pv[3] * X * X + pv[4] * X * Y + pv[5] * Y * Y
    return u, v


def _particles(D, sig):
    P = np.maximum(D, 0.0)
    mx = nd.maximum_filter(P, size=3, mode='nearest')
    mask = (P >= mx) & (P > 1.35 * sig)
    cand = np.argwhere(mask)
    if len(cand) > 0:
        yy = cand[:, 0]
        xx = cand[:, 1]
        keep = ((yy >= 2) & (yy <= 125) & (xx >= 2) & (xx <= 125)
                & ((yy - 63.5) ** 2 + (xx - 63.5) ** 2 < 63.0 ** 2))
        cand = cand[keep]
    if len(cand) == 0:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0)

    if len(cand) > 2400:
        vals = P[cand[:, 0], cand[:, 1]]
        order = np.argsort(-vals, kind='stable')[:2400]
        cand = cand[order]

    DX = np.tile(np.arange(-2, 3), (5, 1)).astype(float)
    DY = np.tile(np.arange(-2, 3)[:, None], (1, 5)).astype(float)
    circ = (DX * DX + DY * DY) <= 5.0

    xs, ys, ms, pk = [], [], [], []
    for y, x in cand:
        y = int(y)
        x = int(x)
        patch = D[y - 2:y + 3, x - 2:x + 3]
        peak = float(max(P[y, x], 0.0))
        w = np.maximum(patch - 0.25 * peak, 0.0) * circ
        mass = float(w.sum())
        if mass < 2.6 * sig:
            continue
        cx = x + float((w * DX).sum()) / mass
        cy = y + float((w * DY).sum()) / mass
        xs.append(cx)
        ys.append(cy)
        ms.append(mass)
        pk.append(peak)

    if not xs:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0)
    return (np.asarray(xs), np.asarray(ys),
            np.asarray(ms), np.asarray(pk))


def _match(ax, ay, am, ap, bx, by, bm, bp, pu, pv, rad):
    if len(ax) == 0 or len(bx) == 0:
        return np.empty(0, int), np.empty(0, int)
    u, v = _poly_eval(pu, pv, ax, ay)
    px = ax + u
    py = ay + v

    cell = max(rad, 0.65)
    grid = {}
    for j in range(len(bx)):
        key = (int(np.floor(by[j] / cell)), int(np.floor(bx[j] / cell)))
        grid.setdefault(key, []).append(j)

    r2max = rad * rad
    eps = 1e-9
    best_b = np.full(len(ax), -1, int)
    best_c = np.full(len(ax), 1e30, float)

    for i in range(len(ax)):
        gx = int(np.floor(px[i] / cell))
        gy = int(np.floor(py[i] / cell))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                lst = grid.get((gy + dy, gx + dx))
                if not lst:
                    continue
                for j in lst:
                    ddx = bx[j] - px[i]
                    ddy = by[j] - py[i]
                    d2 = ddx * ddx + ddy * ddy
                    if d2 < r2max:
                        mr = np.log((am[i] + eps) / (bm[j] + eps))
                        cost = d2 + 0.06 * mr * mr
                        if cost < best_c[i]:
                            best_c[i] = cost
                            best_b[i] = j

    assigned = {}
    for i in range(len(ax)):
        j = best_b[i]
        if j >= 0:
            c = best_c[i]
            if j not in assigned or c < assigned[j][0]:
                assigned[j] = (c, i)

    ia, ib = [], []
    for j, (c, i) in assigned.items():
        if best_b[i] == j:
            ia.append(i)
            ib.append(j)
    return np.asarray(ia, int), np.asarray(ib, int)


def _fit_field(x, y, du, dv, base, quad=True, sigma_px=None):
    n = len(x)
    if n == 0:
        return None
    X = (x - 63.5) / 10.0
    Y = (y - 63.5) / 10.0
    if quad and n >= 9:
        D = np.column_stack([np.ones(n), X, Y, X * X, X * Y, Y * Y])
        is_quad = True
    else:
        D = np.column_stack([np.ones(n), X, Y])
        is_quad = False

    w = np.maximum(base, 0.0)
    if sigma_px is not None:
        rr2 = (x - 63.5) ** 2 + (y - 63.5) ** 2
        w = w * np.exp(-rr2 / (2.0 * sigma_px * sigma_px))
    sw = float(np.max(w))
    if sw <= 1e-20:
        return None
    w = w / sw
    k = D.shape[1]
    coef = np.zeros((k, 2), float)

    for it in range(4):
        H = D.T @ (D * w[:, None])
        tr = max(float(np.trace(H)), 1e-12)
        reg = (1e-4 if n >= 12 else 8e-4) * tr / k
        H += np.eye(k) * reg + np.eye(k) * 1e-12
        rhs = D.T @ (w[:, None] * np.column_stack([du, dv]))
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(H, rhs, rcond=None)[0]
        if it < 3 and n > k:
            res = np.hypot(du - D @ coef[:, 0], dv - D @ coef[:, 1])
            delta = max(0.28, 2.4 * float(np.median(res)))
            hub = np.minimum(1.0, delta / (res + 1e-9))
            ww = np.maximum(base, 0.0)
            if sigma_px is not None:
                rr2 = (x - 63.5) ** 2 + (y - 63.5) ** 2
                ww = ww * np.exp(-rr2 / (2.0 * sigma_px * sigma_px))
            w = (ww / (float(np.max(ww)) + 1e-30)) * hub
    return coef, is_quad


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    DA = _prep(A, G)
    DB = _prep(B, G)
    vals = np.concatenate([DA.ravel(), DB.ravel()])
    medv = float(np.median(vals))
    sig = 1.4826 * float(np.median(np.abs(vals - medv)))
    sig = max(sig, 1e-6)
    sig2 = sig * sig

    PA = np.maximum(DA, 0.0)
    PB = np.maximum(DB, 0.0)

    n = 128
    Y, X = np.mgrid[:n, :n].astype(float)
    xn = (X - 63.5) / 10.0
    yn = (Y - 63.5) / 10.0
    xn2 = xn * xn
    yn2 = yn * yn
    xyn = xn * yn

    pu = np.zeros(6)
    pv = np.zeros(6)

    # Fast block-correlation seed. It is used mainly to identify particle pairs.
    stages = (
        (21, 8, (-20, -10, 0, 10, 20), 31.0, 1),
        (13, 4, (-16, -8, 0, 8, 16), 22.0, 1),
        (11, 2, (-8, -4, 0, 4, 8), 15.0, 3),
    )

    for W, R, offs, sigma_px, order in stages:
        U = pu[0] + pu[1] * xn + pu[2] * yn + pu[3] * xn2 + pu[4] * xyn + pu[5] * yn2
        V = pv[0] + pv[1] * xn + pv[2] * yn + pv[3] * xn2 + pv[4] * xyn + pv[5] * yn2
        yA = Y - 0.5 * V
        xA = X - 0.5 * U
        yB = Y + 0.5 * V
        xB = X + 0.5 * U
        Aw = nd.map_coordinates(PA, [yA, xA], order=order, mode='constant', cval=0.0)
        Bw = nd.map_coordinates(PB, [yB, xB], order=order, mode='constant', cval=0.0)
        x, y, us, vs, wt = _measure(Aw, Bw, W, R, sig2, sigma_px, offs)
        if len(x) >= 1:
            cu, cv = _fit_res(x, y, us, vs, wt, W)
            pu += cu
            pv += cv

    m2 = 8.25 / 100.0
    seed_u = float(pu[0] + (pu[3] + pu[5]) * m2)
    seed_v = float(pv[0] + (pv[3] + pv[5]) * m2)
    if not (np.isfinite(seed_u) and np.isfinite(seed_v)):
        seed_u = seed_v = 0.0
        pu = np.zeros(6)
        pv = np.zeros(6)

    # Particle centroids in the two original frames.
    ax, ay, am, ap = _particles(DA, sig)
    bx, by, bm, bp = _particles(DB, sig)
    if len(ax) < 4 or len(bx) < 4:
        return seed_u, seed_v

    # Keep only the central wide context for matching.
    ra = np.hypot(ax - 63.5, ay - 63.5)
    keep = ra < 52.0
    ax, ay, am, ap = ax[keep], ay[keep], am[keep], ap[keep]
    if len(ax) < 4:
        return seed_u, seed_v

    ia, ib = _match(ax, ay, am, ap, bx, by, bm, bp, pu, pv, 2.4)
    if len(ia) < 5:
        ia, ib = _match(ax, ay, am, ap, bx, by, bm, bp, pu, pv, 3.4)

    if len(ia) >= 4:
        du = bx[ib] - ax[ia]
        dv = by[ib] - ay[ia]
        base = np.sqrt(np.maximum(am[ia] * bm[ib], 1e-20))
        cf = _fit_field(ax[ia], ay[ia], du, dv, base, quad=(len(ia) >= 8))
        if cf is not None:
            coef, is_quad = cf
            if is_quad:
                pu = coef[:, 0].copy()
                pv = coef[:, 1].copy()
            else:
                pu = np.zeros(6)
                pv = np.zeros(6)
                pu[:3] = coef[:, 0]
                pv[:3] = coef[:, 1]

    ia2, ib2 = _match(ax, ay, am, ap, bx, by, bm, bp, pu, pv, 1.35)
    if len(ia2) >= 5:
        ia, ib = ia2, ib2

    if len(ia) < 4:
        return seed_u, seed_v

    px = ax[ia]
    py = ay[ia]
    du = bx[ib] - px
    dv = by[ib] - py

    # Reliability weight from particle SNR and matched mass.
    conf = np.sqrt(np.maximum(ap[ia] * bp[ib], 1e-20)) / sig
    conf = np.clip(conf, 0.25, 4.0)
    mr = np.abs(np.log((am[ia] + 1e-9) / (bm[ib] + 1e-9)))
    conf = conf / (1.0 + 0.35 * mr)

    rr = np.hypot(px - 63.5, py - 63.5)
    m = len(px)
    if m >= 8:
        rs = np.sort(rr)
        kt = min(m - 1, 28)
        sig_s = float(np.clip(rs[kt] / 1.55, 10.0, 34.0))
        cf = _fit_field(px, py, du, dv, conf, quad=(m >= 12), sigma_px=sig_s)
    elif m >= 5:
        cf = _fit_field(px, py, du, dv, conf, quad=False, sigma_px=None)
    else:
        return seed_u, seed_v

    if cf is None:
        return seed_u, seed_v

    coef, is_quad = cf
    if is_quad:
        u = float(coef[0, 0] + (coef[3, 0] + coef[5, 0]) * m2)
        v = float(coef[0, 1] + (coef[3, 1] + coef[5, 1]) * m2)
    else:
        u = float(coef[0, 0])
        v = float(coef[0, 1])

    if not (np.isfinite(u) and np.isfinite(v)):
        return seed_u, seed_v

    if m < 8:
        u = 0.5 * u + 0.5 * seed_u
        v = 0.5 * v + 0.5 * seed_v

    if np.hypot(u - seed_u, v - seed_v) > 3.0:
        return seed_u, seed_v

    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
