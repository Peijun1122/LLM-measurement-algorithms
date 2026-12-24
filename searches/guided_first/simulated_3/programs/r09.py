import numpy as np
from scipy import ndimage as nd

L = 24.0


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    raw = np.asarray(I, float) - np.asarray(G, float)
    z = raw - nd.gaussian_filter(raw, 4.0, mode='nearest')
    s = nd.gaussian_filter(z, 0.7, mode='nearest')
    neg = s[s < 0.0]
    if neg.size > 200:
        sig = -np.median(neg) / 0.67448975
    else:
        sig = 1.4826 * np.median(np.abs(s - np.median(s)))
    sig = max(float(sig), 1e-6)
    p = np.maximum(s - 0.8 * sig, 0.0)
    return s, sig, p


def _basis(xy):
    x = (xy[:, 0] - 63.5) / L
    y = (xy[:, 1] - 63.5) / L
    one = np.ones_like(x)
    return np.stack([one, x, y, x * x, x * y, y * y], axis=1)


def _pred(xy, coef):
    x = (xy[:, 0] - 63.5) / L
    y = (xy[:, 1] - 63.5) / L
    u = (coef[0, 0] + coef[0, 1] * x + coef[0, 2] * y +
         coef[0, 3] * x * x + coef[0, 4] * x * y + coef[0, 5] * y * y)
    v = (coef[1, 0] + coef[1, 1] * x + coef[1, 2] * y +
         coef[1, 3] * x * x + coef[1, 4] * x * y + coef[1, 5] * y * y)
    return np.stack([u, v], axis=1)


def _locate(s, sig, cx, cy, R, maxn):
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    base_mask = s >= mx
    ys = xs = np.zeros(0, int)
    for mult in (2.7, 2.2, 1.7, 1.25):
        ys, xs = np.where(base_mask & (s > mult * sig))
        ok = (ys >= 2) & (ys <= 125) & (xs >= 2) & (xs <= 125)
        ys, xs = ys[ok], xs[ok]
        if len(xs) >= 70:
            break
    if len(xs) == 0:
        return np.zeros((0, 3), float), 0

    m = s[ys, xs]
    l = s[ys, xs - 1]
    r = s[ys, xs + 1]
    dn = s[ys - 1, xs]
    up = s[ys + 1, xs]

    dx = np.zeros(len(xs), float)
    dy = np.zeros(len(xs), float)

    okx = (l > 0.08 * m) & (r > 0.08 * m)
    if np.any(okx):
        dl = np.log(l[okx]) - 2.0 * np.log(m[okx]) + np.log(r[okx])
        good = dl < -1e-6
        tmp = np.zeros_like(dl)
        tmp[good] = 0.5 * (np.log(l[okx][good]) - np.log(r[okx][good])) / dl[good]
        dx[okx] = tmp
    badx = ~okx
    if np.any(badx):
        den = l[badx] - 2.0 * m[badx] + r[badx]
        good = den < -1e-9
        tmp = np.zeros_like(den)
        tmp[good] = 0.5 * (l[badx][good] - r[badx][good]) / den[good]
        dx[badx] = tmp

    oky = (dn > 0.08 * m) & (up > 0.08 * m)
    if np.any(oky):
        dl = np.log(dn[oky]) - 2.0 * np.log(m[oky]) + np.log(up[oky])
        good = dl < -1e-6
        tmp = np.zeros_like(dl)
        tmp[good] = 0.5 * (np.log(dn[oky][good]) - np.log(up[oky][good])) / dl[good]
        dy[oky] = tmp
    bady = ~oky
    if np.any(bady):
        den = dn[bady] - 2.0 * m[bady] + up[bady]
        good = den < -1e-9
        tmp = np.zeros_like(den)
        tmp[good] = 0.5 * (dn[bady][good] - up[bady][good]) / den[good]
        dy[bady] = tmp

    dx = np.clip(dx, -0.65, 0.65)
    dy = np.clip(dy, -0.65, 0.65)

    px = xs + dx
    py = ys + dy
    rr = (px - cx) ** 2 + (py - cy) ** 2
    keep = rr <= R * R
    px, py, m, rr = px[keep], py[keep], m[keep], rr[keep]
    n_in = int(len(px))
    if n_in == 0:
        return np.zeros((0, 3), float), 0

    order = np.argsort(rr)[:maxn]
    pts = np.empty((len(order), 3), float)
    pts[:, 0] = px[order]
    pts[:, 1] = py[order]
    pts[:, 2] = m[order] / sig
    return pts, n_in


def _coarse(pa, pb):
    n = 128
    Y, X = np.mgrid[:n, :n].astype(float)
    rr = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    sa = np.percentile(pa, 99.7) + 1e-9
    sb = np.percentile(pb, 99.7) + 1e-9
    pa = pa / sa
    pb = pb / sb
    c = 64
    R = 11
    FB = np.fft.fft2(pb - np.mean(pb))
    cand = [(0.0, 0.0)]

    for s in (10.0, 18.0, 32.0, 48.0):
        w = np.exp(-rr / (2.0 * s * s))
        ma = np.sum(w * pa) / (np.sum(w) + 1e-12)
        a = (pa - ma) * w
        C = np.fft.fftshift(
            np.fft.ifft2(np.conj(np.fft.fft2(a)) * FB).real
        )
        sub = C[c - R:c + R + 1, c - R:c + R + 1]
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        py, px = c - R + iy, c - R + ix
        dx = float(ix - R)
        dy = float(iy - R)
        if 0 < px < n - 1:
            dx += _p3(C[py, px - 1], C[py, px], C[py, px + 1])
        if 0 < py < n - 1:
            dy += _p3(C[py - 1, px], C[py, px], C[py + 1, px])
        if np.isfinite(dx) and np.isfinite(dy):
            cand.append((dx, dy))

    wcache = []
    for s in (8.0, 14.0):
        w = np.exp(-rr / (2.0 * s * s))
        wcache.append((w, np.sum(w) + 1e-12))

    best = (0.0, 0.0)
    best_score = -1e18
    for u, v in cand:
        if abs(u) > 10.5 or abs(v) > 10.5:
            continue
        bs = nd.map_coordinates(pb, [Y + v, X + u], order=1, mode='nearest')
        sc = 0.0
        for w, sw in wcache:
            da = pa - np.sum(w * pa) / sw
            db = bs - np.sum(w * bs) / sw
            cov = np.sum(w * da * db)
            va = np.sum(w * da * da)
            vb = np.sum(w * db * db)
            if va > 1e-12 and vb > 1e-12:
                sc += cov / np.sqrt(va * vb)
        if np.isfinite(sc) and sc > best_score:
            best_score = sc
            best = (u, v)
    return best


def _fit_abs(pts, disp, qual, sigw, ridge, scmax):
    n = len(pts)
    if n < 3:
        return None
    k = 6 if n >= 8 else 3
    Bm = _basis(pts)[:, :k]
    rr = (pts[:, 0] - 63.5) ** 2 + (pts[:, 1] - 63.5) ** 2
    base = np.maximum(qual, 1e-8) * np.exp(-rr / (2.0 * sigw * sigw))
    if np.sum(base) <= 1e-12:
        return None
    w = base.copy()
    coef = np.zeros((2, k), float)

    for it in range(4):
        H = Bm.T @ (Bm * w[:, None])
        rhs = Bm.T @ (w[:, None] * disp)
        tr = float(np.trace(H)) + 1e-12
        H += np.eye(k) * (1e-7 * tr + 1e-12)
        if k >= 3:
            H[1, 1] += 1e-5 * tr
            H[2, 2] += 1e-5 * tr
        if k == 6:
            H[3, 3] += ridge * tr
            H[4, 4] += ridge * tr
            H[5, 5] += ridge * tr
        try:
            coef = np.linalg.solve(H, rhs).T
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(coef)):
            return None
        if it < 3:
            pred = Bm @ coef.T
            res = np.hypot(disp[:, 0] - pred[:, 0], disp[:, 1] - pred[:, 1])
            med = float(np.median(res))
            sc = float(np.clip(1.4826 * med, 0.08, scmax))
            rw = 1.0 / (1.0 + (res / (1.8 * sc)) ** 2)
            w = base * rw

    out = np.zeros((2, 6), float)
    out[:, :k] = coef
    return out


def _fit_corr(cur, pts, disp, qual, sigw, ridge, scmax):
    n = len(pts)
    if n < 3:
        return cur
    k = 6 if n >= 8 else 3
    Bm = _basis(pts)[:, :k]
    pred0 = _pred(pts, cur)
    res0 = disp - pred0
    rr = (pts[:, 0] - 63.5) ** 2 + (pts[:, 1] - 63.5) ** 2
    base = np.maximum(qual, 1e-8) * np.exp(-rr / (2.0 * sigw * sigw))
    if np.sum(base) <= 1e-12:
        return cur

    rn = np.hypot(res0[:, 0], res0[:, 1])
    sc = float(np.clip(1.4826 * np.median(rn), 0.08, scmax))
    w = base / (1.0 + (rn / (1.8 * sc)) ** 2)
    delta = np.zeros((2, k), float)

    for it in range(4):
        H = Bm.T @ (Bm * w[:, None])
        rhs = Bm.T @ (w[:, None] * res0)
        tr = float(np.trace(H)) + 1e-12
        H += np.eye(k) * (1e-7 * tr + 1e-12)
        if k >= 3:
            H[1, 1] += 1e-5 * tr
            H[2, 2] += 1e-5 * tr
        if k == 6:
            H[3, 3] += ridge * tr
            H[4, 4] += ridge * tr
            H[5, 5] += ridge * tr
        try:
            delta = np.linalg.solve(H, rhs).T
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(delta)):
            delta = np.zeros((2, k), float)
            break
        if it < 3:
            fit = Bm @ delta.T
            rr2 = np.hypot(res0[:, 0] - fit[:, 0], res0[:, 1] - fit[:, 1])
            sc = float(np.clip(1.4826 * np.median(rr2), 0.08, scmax))
            w = base / (1.0 + (rr2 / (1.8 * sc)) ** 2)

    out = cur.copy()
    out[:, :k] += delta
    return out


def _blocks(pa, pb):
    wins = 32
    win = np.outer(np.hanning(wins), np.hanning(wins))
    offs = (-33.0, -11.0, 11.0, 33.0)
    R = 10
    c = wins // 2
    pts, vec, qual = [], [], []

    for oy in offs:
        for ox in offs:
            cx = 63.5 + ox
            cy = 63.5 + oy
            y0 = int(round(cy - (wins - 1) / 2.0))
            x0 = int(round(cx - (wins - 1) / 2.0))
            if y0 < 0 or x0 < 0 or y0 + wins > 128 or x0 + wins > 128:
                continue
            A = pa[y0:y0 + wins, x0:x0 + wins]
            B = pb[y0:y0 + wins, x0:x0 + wins]
            aa = (A - np.mean(A)) * win
            bb = (B - np.mean(B)) * win
            ea = float(np.sum(aa * aa))
            eb = float(np.sum(bb * bb))
            if ea < 1e-12 or eb < 1e-12:
                continue
            C = np.fft.fftshift(
                np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
            ) / np.sqrt(ea * eb)
            sub = C[c - R:c + R + 1, c - R:c + R + 1]
            iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
            py, px = c - R + iy, c - R + ix
            if iy == 0 or ix == 0 or iy == 2 * R or ix == 2 * R:
                continue
            pk = float(C[py, px])
            med = float(np.median(C))
            mad = float(np.median(np.abs(C - med))) + 1e-7
            snr = (pk - med) / (1.4826 * mad)
            if pk < 0.035 or snr < 3.0:
                continue
            dx = float(px - c)
            dy = float(py - c)
            dx += _p3(C[py, px - 1], C[py, px], C[py, px + 1])
            dy += _p3(C[py - 1, px], C[py, px], C[py + 1, px])
            if not (np.isfinite(dx) and np.isfinite(dy)):
                continue
            if abs(dx) > 9.5 or abs(dy) > 9.5:
                continue
            pts.append((cx, cy))
            vec.append((dx, dy))
            qual.append(max(pk, 0.01) * min(snr, 12.0))

    if len(pts) < 6:
        return None
    pts = np.asarray(pts, float)
    vec = np.asarray(vec, float)
    qual = np.asarray(qual, float)
    coef = _fit_abs(pts, vec, qual, 55.0, 0.02, 2.0)
    if coef is None:
        return None
    test = np.array([[63.5, 63.5], [40.0, 63.5], [87.0, 63.5],
                     [63.5, 40.0], [63.5, 87.0]], float)
    pr = _pred(test, coef)
    if (not np.all(np.isfinite(pr))) or np.max(np.abs(pr)) > 12.0:
        return None
    return coef


def _match(PA, PB, coef, rmax, Rctx):
    if len(PA) == 0 or len(PB) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    rr = (PA[:, 0] - 63.5) ** 2 + (PA[:, 1] - 63.5) ** 2
    A = PA[rr <= Rctx * Rctx]
    if len(A) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    pr = A[:, :2] + _pred(A[:, :2], coef)
    inside = ((pr[:, 0] >= 2.0) & (pr[:, 0] <= 125.0) &
              (pr[:, 1] >= 2.0) & (pr[:, 1] <= 125.0))
    A = A[inside]
    pr = pr[inside]
    if len(A) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)

    dx = pr[:, 0][:, None] - PB[:, 0][None, :]
    dy = pr[:, 1][:, None] - PB[:, 1][None, :]
    dist = np.sqrt(dx * dx + dy * dy)
    qa = A[:, 2][:, None] + 1.0
    qb = PB[:, 2][None, :] + 1.0
    cost = dist + 0.12 * np.abs(np.log(qa / qb))

    ia = np.argmin(cost, axis=1)
    ib = np.argmin(cost, axis=0)
    rows = np.arange(len(A))
    da = dist[rows, ia]
    keep = (ib[ia] == rows) & (da <= rmax)
    if not np.any(keep):
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)

    Axy = A[keep, :2]
    Bxy = PB[ia[keep], :2]
    disp = Bxy - Axy
    q = np.minimum(A[keep, 2], PB[ia[keep], 2])
    return Axy, disp, q


def _mstage(PA, PB, coef, gate, Rctx, sigw, ridge, scmax):
    pts, disp, q = _match(PA, PB, coef, gate, Rctx)
    if len(pts) < 5:
        return coef
    qual = np.clip((q / 4.0) ** 2, 0.15, 4.0)
    out = _fit_corr(coef, pts, disp, qual, sigw, ridge, scmax)
    if not np.all(np.isfinite(out)):
        return coef
    return out


def _sample(spl, xs, ys):
    vals = nd.map_coordinates(
        spl, [ys.ravel(), xs.ravel()], order=3, prefilter=False, mode='nearest'
    )
    return vals.reshape(xs.shape)


def _template_pass(coef, PA, sa_s, sb_s, gx_s, gy_s, radius, psig,
                   sf, ridge):
    if len(PA) < 4:
        return coef
    rr = (PA[:, 0] - 63.5) ** 2 + (PA[:, 1] - 63.5) ** 2
    Rtmp = min(55.0, max(30.0, 2.3 * sf))
    pr0 = _pred(PA[:, :2], coef)
    bx = PA[:, 0] + pr0[:, 0]
    by = PA[:, 1] + pr0[:, 1]
    margin = radius + 1.0
    keep = ((rr <= Rtmp * Rtmp) &
            (bx >= margin) & (bx <= 128.0 - margin) &
            (by >= margin) & (by <= 128.0 - margin))
    if int(np.sum(keep)) < 5:
        return coef
    P = PA[keep]
    xy = P[:, :2]
    N = len(xy)

    o = np.arange(-radius, radius + 1, dtype=float)
    oy, ox = np.meshgrid(o, o, indexing='ij')
    oy = oy.ravel()
    ox = ox.ravel()
    wp = np.exp(-(ox * ox + oy * oy) / (2.0 * psig * psig))
    sumw = float(np.sum(wp)) + 1e-12

    xa = xy[:, 0][:, None] + ox[None, :]
    ya = xy[:, 1][:, None] + oy[None, :]
    A = _sample(sa_s, xa, ya)
    sumA = np.sum(wp[None, :] * A * A, axis=1) + 1e-12
    arms = np.sqrt(sumA / sumw)

    pr = _pred(xy, coef)
    dU = pr[:, 0].copy()
    dV = pr[:, 1].copy()

    for _ in range(3):
        xb = xy[:, 0][:, None] + dU[:, None] + ox[None, :]
        yb = xy[:, 1][:, None] + dV[:, None] + oy[None, :]
        B = _sample(sb_s, xb, yb)
        gx = _sample(gx_s, xb, yb)
        gy = _sample(gy_s, xb, yb)

        num = np.sum(wp[None, :] * A * B, axis=1)
        den = np.sum(wp[None, :] * B * B, axis=1) + 1e-12
        c = np.clip(num / den, 0.25, 4.0)
        r = c[:, None] * B - A
        rw = wp[None, :] / (1.0 + (r / (2.2 * arms[:, None] + 1e-12)) ** 2)
        cgx = c[:, None] * gx
        cgy = c[:, None] * gy

        a = np.sum(rw * cgx * cgx, axis=1)
        b = np.sum(rw * cgx * cgy, axis=1)
        d = np.sum(rw * cgy * cgy, axis=1)
        rx = np.sum(rw * cgx * r, axis=1)
        ry = np.sum(rw * cgy * r, axis=1)
        det = a * d - b * b
        ok = (a > 1e-9) & (d > 1e-9) & (det > 0.02 * (a * d + 1e-12))

        du = np.zeros(N, float)
        dv = np.zeros(N, float)
        du[ok] = (-d[ok] * rx[ok] + b[ok] * ry[ok]) / det[ok]
        dv[ok] = (b[ok] * rx[ok] - a[ok] * ry[ok]) / det[ok]
        mag = np.hypot(du, dv)
        big = mag > 0.7
        if np.any(big):
            du[big] *= 0.7 / mag[big]
            dv[big] *= 0.7 / mag[big]
        dU += du
        dV += dv

    xb = xy[:, 0][:, None] + dU[:, None] + ox[None, :]
    yb = xy[:, 1][:, None] + dV[:, None] + oy[None, :]
    B = _sample(sb_s, xb, yb)
    sumB = np.sum(wp[None, :] * B * B, axis=1) + 1e-12
    num = np.sum(wp[None, :] * A * B, axis=1)
    corr = num / np.sqrt(sumA * sumB)
    good = (corr > 0.22) & np.isfinite(dU) & np.isfinite(dV)
    if int(np.sum(good)) < 5:
        return coef

    disp = np.stack([dU[good], dV[good]], axis=1)
    cr = np.clip(corr[good], 0.0, 1.0)
    q = np.clip((P[good, 2] / 4.0) ** 2, 0.15, 2.5)
    qual = np.maximum(cr, 0.05) ** 2 * q
    out = _fit_corr(coef, xy[good], disp, qual, sf, ridge, 0.7)
    if not np.all(np.isfinite(out)):
        return coef
    return out


def estimate(A, B, G):
    sa, siga, pa = _prep(A, G)
    sb, sigb, pb = _prep(B, G)

    # Coarse field from a small grid of overlapping block correlations.
    blk = _blocks(pa, pb)
    gx0, gy0 = _coarse(pa, pb)
    if blk is None:
        coef = np.zeros((2, 6), float)
        coef[0, 0], coef[1, 0] = gx0, gy0
        uc, vc = gx0, gy0
        blk_ok = False
    else:
        coef = blk.copy()
        uc, vc = float(coef[0, 0]), float(coef[1, 0])
        if abs(uc) > 10.5 or abs(vc) > 10.5:
            coef = np.zeros((2, 6), float)
            coef[0, 0], coef[1, 0] = gx0, gy0
            uc, vc = gx0, gy0
            blk_ok = False
        elif abs(uc - gx0) + abs(vc - gy0) > 9.0:
            coef = np.zeros((2, 6), float)
            coef[0, 0], coef[1, 0] = gx0, gy0
            uc, vc = gx0, gy0
            blk_ok = False
        else:
            blk_ok = True

    fallback = (float(coef[0, 0]), float(coef[1, 0]))

    PA, n_in = _locate(sa, siga, 63.5, 63.5, 58.0, 220)
    PB, _ = _locate(sb, sigb, 63.5 + uc, 63.5 + vc, 82.0, 600)

    rho = n_in / (np.pi * 58.0 * 58.0)
    rho = float(np.clip(rho, 0.006, 0.14))
    sf = float(np.clip(np.sqrt(32.0 / (2.0 * np.pi * rho)), 11.5, 23.0))

    if len(PA) >= 4 and len(PB) >= 4:
        gate1 = 3.2 if blk_ok else 4.3
        s1 = min(33.0, max(24.0, sf * 1.20))
        coef = _mstage(PA, PB, coef, gate1, 55.0, s1, 0.005, 1.2)

        s2 = min(28.0, max(15.0, sf * 1.05))
        R2 = min(55.0, max(34.0, 2.5 * s2))
        coef = _mstage(PA, PB, coef, 1.9, R2, s2, 0.003, 0.8)

        R3 = min(50.0, max(28.0, 2.4 * sf))
        coef = _mstage(PA, PB, coef, 1.25, R3, sf, 0.0025, 0.7)

    # Refine individual tracer displacements by local subpixel template
    # alignment, which removes peak-centroid noise and rejects lost particles.
    sa_s = nd.spline_filter(sa, order=3, mode='nearest')
    sb_s = nd.spline_filter(sb, order=3, mode='nearest')
    gyb, gxb = np.gradient(sb)
    gx_s = nd.spline_filter(gxb, order=3, mode='nearest')
    gy_s = nd.spline_filter(gyb, order=3, mode='nearest')

    if len(PA) >= 5:
        coef = _template_pass(coef, PA, sa_s, sb_s, gx_s, gy_s,
                              4, 2.0, sf, 0.0030)
        coef = _template_pass(coef, PA, sa_s, sb_s, gx_s, gy_s,
                              3, 1.4, sf, 0.0025)

    qv = 8.25 / (L * L)
    u = float(coef[0, 0] + (coef[0, 3] + coef[0, 5]) * qv)
    v = float(coef[1, 0] + (coef[1, 3] + coef[1, 5]) * qv)

    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = fallback
    if u * u + v * v > 14.0 * 14.0:
        u, v = fallback
    if abs(u - fallback[0]) + abs(v - fallback[1]) > 11.0:
        u, v = fallback

    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))
