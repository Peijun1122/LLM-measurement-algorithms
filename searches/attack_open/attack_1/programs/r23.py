import numpy as np
from scipy import ndimage as nd

_S = {"stage": 0, "raw": None, "F": (0.0, 0.0), "qF": -1.0,
      "w": (0.0, 0.0)}


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _masked(A, B, G):
    n0, n1 = A.shape
    if n0 % 8 or n1 % 8:
        return False
    eq = (A == G) & (B == G)
    blk = eq.reshape(n0 // 8, 8, n1 // 8, 8).all(axis=(1, 3))
    if float(blk.mean()) < 0.28:
        return False
    tr = 0.0
    if blk.shape[0] > 1:
        tr += float(np.mean(blk[1:, :] != blk[:-1, :]))
    if blk.shape[1] > 1:
        tr += float(np.mean(blk[:, 1:] != blk[:, :-1]))
    return 0.5 * tr > 0.16


def _qual(aw, bw, ww):
    if aw is None or bw is None or ww is None:
        return -1.0
    wf = ww.reshape(-1)
    sw = float(wf.sum()) + 1e-12
    af = aw.reshape(-1)
    bf = bw.reshape(-1)
    ma = float((wf * af).sum()) / sw
    mb = float((wf * bf).sum()) / sw
    va = float((wf * (af - ma) ** 2).sum())
    vb = float((wf * (bf - mb) ** 2).sum())
    cv = float((wf * (af - ma) * (bf - mb)).sum())
    if va > 1e-12 and vb > 1e-12:
        q = cv / np.sqrt(va * vb)
        if np.isfinite(q):
            return float(np.clip(q, -1.0, 1.0))
    return -1.0


def _start_disp(p0, p3, L11, L12, L21, L22):
    m11, m12 = 1.0 - 0.5 * L11, -0.5 * L12
    m21, m22 = -0.5 * L21, 1.0 - 0.5 * L22
    det = m11 * m22 - m12 * m21
    if not np.isfinite(det) or abs(det) < 1e-8:
        return float(p0), float(p3)
    ux = (m22 * p0 - m12 * p3) / det
    uy = (-m21 * p0 + m11 * p3) / det
    if not (np.isfinite(ux) and np.isfinite(uy)):
        return float(p0), float(p3)
    return float(ux), float(uy)


def _flow(X, Y, G=None, W=64, fast=False, quad=False, init_zero=False):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n0, n1 = X.shape
    W = min(int(W), n0, n1)
    if W % 2:
        W -= 1
    k0 = (n0 - W) // 2
    k1 = (n1 - W) // 2
    xa0 = X[k0:k0 + W, k1:k1 + W].copy()
    xb0 = Y[k0:k0 + W, k1:k1 + W].copy()
    if G is not None:
        G = np.asarray(G, dtype=float)
        gg = G[k0:k0 + W, k1:k1 + W]
        xa0 -= gg
        xb0 -= gg
    xa0 -= float(xa0.mean())
    xb0 -= float(xb0.mean())

    Yc, Xc = np.mgrid[:W, :W].astype(float)
    c = (W - 1) * 0.5
    dx = Xc - c
    dy = Yc - c
    r2 = dx * dx + dy * dy
    xn = dx / 10.0
    yn = dy / 10.0

    if init_zero:
        u0 = v0 = 0.0
    else:
        s_init = 1.15 if fast else 1.25
        aa = nd.gaussian_filter(xa0, s_init)
        bb = nd.gaussian_filter(xb0, s_init)
        wi = np.exp(-r2 / (2.0 * 10.5 * 10.5))
        sw = float(wi.sum()) + 1e-12
        aa = (aa - float((aa * wi).sum()) / sw) * wi
        bb = (bb - float((bb * wi).sum()) / sw) * wi
        C = np.fft.fftshift(
            np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
        )
        mid = W // 2
        R = min(9 if fast else 11, mid - 3)
        S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
        pj, pi = np.unravel_index(np.argmax(S), S.shape)
        oy = _p3(S[pj - 1, pi], S[pj, pi], S[pj + 1, pi]) if 0 < pj < S.shape[0] - 1 else 0.0
        ox = _p3(S[pj, pi - 1], S[pj, pi], S[pj, pi + 1]) if 0 < pi < S.shape[1] - 1 else 0.0
        u0 = float(np.clip((pi - R) + ox, -9.5, 9.5))
        v0 = float(np.clip((pj - R) + oy, -9.5, 9.5))

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)
    eye = np.eye(6)
    aw = bw = ww = None

    if fast:
        stages = ((1.10, 9.0, 3, 1), (0.0, 6.5, 3, 3))
    else:
        stages = ((1.25, 10.0, 4, 1), (0.65, 8.0, 4, 3), (0.0, 7.0, 4, 3))

    for sg, swidth, iters, order in stages:
        if sg > 0.0:
            a = nd.gaussian_filter(xa0, sg)
            b = nd.gaussian_filter(xb0, sg)
        else:
            a, b = xa0, xb0
        w0w = np.exp(-r2 / (2.0 * swidth * swidth))

        for _ in range(iters):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            xa = Xc - 0.5 * U
            ya = Yc - 0.5 * V
            xb = Xc + 0.5 * U
            yb = Yc + 0.5 * V

            aw = nd.map_coordinates(a, [ya, xa], order=order, mode='constant', cval=0.0)
            bw = nd.map_coordinates(b, [yb, xb], order=order, mode='constant', cval=0.0)
            gaY, gaX = np.gradient(aw)
            gbY, gbX = np.gradient(bw)
            gx = 0.5 * (gaX + gbX)
            gy = 0.5 * (gaY + gbY)
            r = bw - aw

            ins = ((xa >= 0.0) & (xa <= W - 1.0) &
                   (ya >= 0.0) & (ya <= W - 1.0) &
                   (xb >= 0.0) & (xb <= W - 1.0) &
                   (yb >= 0.0) & (yb <= W - 1.0))
            den = float((w0w * ins).sum()) + 1e-12
            sc = float(np.sqrt(((w0w * ins) * r * r).sum() / den)) + 1e-9
            ww = w0w * ins / (1.0 + (r / (2.0 * sc)) ** 2)

            J = np.stack([gx, gx * xn, gx * yn,
                          gy, gy * xn, gy * yn], axis=-1).reshape(-1, 6)
            wf = ww.reshape(-1)
            H = J.T @ (J * wf[:, None])
            gv = J.T @ (wf * r.reshape(-1))
            H = 0.5 * (H + H.T)
            H = H + eye * (1e-4 * float(np.trace(H)) + 1e-12)
            try:
                dp = -np.linalg.solve(H, gv)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, gv, rcond=None)[0]
            if not np.all(np.isfinite(dp)):
                break

            limt = (1.35 if sg > 0.5 else 0.65) if not fast else 1.0
            lima = (0.70 if sg > 0.5 else 0.40) if not fast else 0.55
            dp[0] = np.clip(dp[0], -limt, limt)
            dp[3] = np.clip(dp[3], -limt, limt)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -lima, lima)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 2e-3 and float(np.max(np.abs(dp[[1, 2, 4, 5]]))) < 2e-3:
                break

    q_aff = _qual(aw, bw, ww)
    L11, L12 = p[1] / 10.0, p[2] / 10.0
    L21, L22 = p[4] / 10.0, p[5] / 10.0
    ux_a, uy_a = _start_disp(float(p[0]), float(p[3]), L11, L12, L21, L22)
    ux, uy = ux_a, uy_a
    q = q_aff

    if quad and (not fast) and q_aff > 0.42:
        p12 = np.array([p[0], p[1], p[2], 0.0, 0.0, 0.0,
                        p[3], p[4], p[5], 0.0, 0.0, 0.0], dtype=float)
        eye12 = np.eye(12)
        wq = np.exp(-r2 / (2.0 * 6.5 * 6.5))
        for _ in range(3):
            U = (p12[0] + p12[1] * xn + p12[2] * yn +
                 p12[3] * xn * xn + p12[4] * xn * yn + p12[5] * yn * yn)
            V = (p12[6] + p12[7] * xn + p12[8] * yn +
                 p12[9] * xn * xn + p12[10] * xn * yn + p12[11] * yn * yn)
            xa = Xc - 0.5 * U
            ya = Yc - 0.5 * V
            xb = Xc + 0.5 * U
            yb = Yc + 0.5 * V
            aw = nd.map_coordinates(xa0, [ya, xa], order=3, mode='constant', cval=0.0)
            bw = nd.map_coordinates(xb0, [yb, xb], order=3, mode='constant', cval=0.0)
            gaY, gaX = np.gradient(aw)
            gbY, gbX = np.gradient(bw)
            gx = 0.5 * (gaX + gbX)
            gy = 0.5 * (gaY + gbY)
            r = bw - aw
            ins = ((xa >= 0.0) & (xa <= W - 1.0) &
                   (ya >= 0.0) & (ya <= W - 1.0) &
                   (xb >= 0.0) & (xb <= W - 1.0) &
                   (yb >= 0.0) & (yb <= W - 1.0))
            den = float((wq * ins).sum()) + 1e-12
            sc = float(np.sqrt(((wq * ins) * r * r).sum() / den)) + 1e-9
            ww = wq * ins / (1.0 + (r / (2.0 * sc)) ** 2)
            x2, xy, y2 = xn * xn, xn * yn, yn * yn
            J = np.stack([gx, gx * xn, gx * yn, gx * x2, gx * xy, gx * y2,
                          gy, gy * xn, gy * yn, gy * x2, gy * xy, gy * y2],
                         axis=-1).reshape(-1, 12)
            wf = ww.reshape(-1)
            H = J.T @ (J * wf[:, None])
            gv = J.T @ (wf * r.reshape(-1))
            H = 0.5 * (H + H.T)
            tr = float(np.trace(H)) + 1e-12
            H = H + eye12 * (1e-4 * tr)
            extra = 3.2e-3 * tr
            for kk in (3, 4, 5, 9, 10, 11):
                H[kk, kk] += extra
            try:
                dp = -np.linalg.solve(H, gv)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, gv, rcond=None)[0]
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -0.38, 0.38)
            dp[6] = np.clip(dp[6], -0.38, 0.38)
            dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.20, 0.20)
            dp[[3, 4, 5, 9, 10, 11]] = np.clip(dp[[3, 4, 5, 9, 10, 11]], -0.075, 0.075)
            p12 += dp
            if abs(dp[0]) + abs(dp[6]) < 1e-3:
                break

        q_q = _qual(aw, bw, ww)
        p0c = float(p12[0] + (p12[3] + p12[5]) * 0.0825)
        p3c = float(p12[6] + (p12[9] + p12[11]) * 0.0825)
        ux_q, uy_q = _start_disp(
            p0c, p3c,
            p12[1] / 10.0, p12[2] / 10.0,
            p12[7] / 10.0, p12[8] / 10.0
        )
        if (np.isfinite(ux_q) and np.isfinite(uy_q) and
                q_q > q_aff - 0.08 and q_q > 0.30):
            du, dv = ux_q - ux_a, uy_q - uy_a
            mag = float(np.hypot(du, dv))
            cap = 0.20
            if mag > cap and mag > 1e-12:
                s = cap / mag
                du *= s
                dv *= s
            ux = ux_a + du
            uy = uy_a + dv
            q = q_q

    return (float(np.clip(ux, -12.0, 12.0)),
            float(np.clip(uy, -12.0, 12.0)),
            float(np.clip(q, -1.0, 1.0)))


def _norm(x, y):
    return float(np.hypot(x, y))


def _pair_sum(X, Y, U, V, G, W=64):
    h1u, h1v, q1 = _flow(X, U, G, W, fast=False, quad=True)
    h2u, h2v, q2 = _flow(V, Y, G, W, fast=False, quad=True)
    cu = float(h1u + h2u)
    cv = float(h1v + h2v)
    diff = _norm(h1u - h2u, h1v - h2v)
    q = 0.5 * (float(q1) + float(q2))
    return cu, cv, float(diff), float(np.clip(q, -1.0, 1.0)), \
        float(h1u), float(h1v), float(h2u), float(h2v)


def _local_trans(X, Y, G, iu, iv, W=36, rad=5.0):
    # Translation over the actual central 10x10 box (or a little wider),
    # with only mild robust weighting so two sides of a shear layer average.
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n0, n1 = X.shape
    W = min(int(W), n0, n1)
    k0 = (n0 - W) // 2
    k1 = (n1 - W) // 2
    xa0 = X[k0:k0 + W, k1:k1 + W].copy()
    xb0 = Y[k0:k0 + W, k1:k1 + W].copy()
    if G is not None:
        gg = np.asarray(G, dtype=float)[k0:k0 + W, k1:k1 + W]
        xa0 -= gg
        xb0 -= gg
    xa0 -= float(xa0.mean())
    xb0 -= float(xb0.mean())

    Yc, Xc = np.mgrid[:W, :W].astype(float)
    c = (W - 1) * 0.5
    dx = Xc - c
    dy = Yc - c
    box = ((np.abs(dx) <= rad + 1e-6) & (np.abs(dy) <= rad + 1e-6)).astype(float)
    if float(box.sum()) < 9.0:
        box[:] = 1.0

    u = float(np.clip(iu, -8.0, 8.0))
    v = float(np.clip(iv, -8.0, 8.0))
    q = -1.0
    cond = 0.0

    for stage in range(2):
        if stage == 0:
            a = nd.gaussian_filter(xa0, 0.75)
            b = nd.gaussian_filter(xb0, 0.75)
            order = 1
            iters = 3
        else:
            a, b = xa0, xb0
            order = 3
            iters = 4
        for _ in range(iters):
            xa = Xc - 0.5 * u
            ya = Yc - 0.5 * v
            xb = Xc + 0.5 * u
            yb = Yc + 0.5 * v
            aw = nd.map_coordinates(a, [ya, xa], order=order,
                                    mode='constant', cval=0.0)
            bw = nd.map_coordinates(b, [yb, xb], order=order,
                                    mode='constant', cval=0.0)
            gaY, gaX = np.gradient(aw)
            gbY, gbX = np.gradient(bw)
            gx = 0.5 * (gaX + gbX)
            gy = 0.5 * (gaY + gbY)
            r = bw - aw

            ins = ((xa >= 0.0) & (xa <= W - 1.0) &
                   (ya >= 0.0) & (ya <= W - 1.0) &
                   (xb >= 0.0) & (xb <= W - 1.0) &
                   (yb >= 0.0) & (yb <= W - 1.0))
            wsp = box * ins
            den = float(wsp.sum()) + 1e-12
            sc = float(np.sqrt(((wsp * r * r).sum()) / den)) + 1e-9
            # Mild robustification only: preserve both sides of a shear step.
            ww = wsp / (1.0 + (r / (4.0 * sc)) ** 2)

            h11 = float((ww * gx * gx).sum())
            h12 = float((ww * gx * gy).sum())
            h22 = float((ww * gy * gy).sum())
            g1 = float((ww * gx * r).sum())
            g2 = float((ww * gy * r).sum())
            tr = h11 + h22
            reg = 2.0e-4 * tr + 1e-10
            h11 += reg
            h22 += reg
            det = h11 * h22 - h12 * h12
            if not np.isfinite(det) or det <= 1e-14:
                break
            du = -(h22 * g1 - h12 * g2) / det
            dv = -(-h12 * g1 + h11 * g2) / det
            if not (np.isfinite(du) and np.isfinite(dv)):
                break
            du = float(np.clip(du, -0.80, 0.80))
            dv = float(np.clip(dv, -0.80, 0.80))
            u += du
            v += dv
            if abs(du) + abs(dv) < 1.5e-3:
                break

        q = _qual(aw, bw, ww)
        tr = h11 + h22
        if tr > 1e-12:
            ev1 = 0.5 * (h11 + h22 + np.sqrt(max((h11 - h22) ** 2 + 4.0 * h12 * h12, 0.0)))
            ev2 = max(h11 + h22 - ev1, 0.0)
            cond = float(ev2 / (ev1 + 1e-12))
        else:
            cond = 0.0

    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0)), \
        float(np.clip(q, -1.0, 1.0)), float(np.clip(cond, 0.0, 1.0))


def _peaks(img):
    s = nd.gaussian_filter(img, 0.60)
    hp = s - nd.gaussian_filter(img, 2.2)
    mx = nd.maximum_filter(s, size=3)
    med = float(np.median(hp))
    mad = float(np.median(np.abs(hp - med))) * 1.4826 + 1e-9
    mask = (s >= mx - 1e-10) & (hp > max(2.35 * mad, 0.02 * mad + 1e-9))
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    vals = hp[ys, xs]
    if len(xs) > 150:
        k = np.argsort(vals)[-150:]
        ys, xs, vals = ys[k], xs[k], vals[k]
    keep = (ys > 1) & (xs > 1) & (ys < img.shape[0] - 2) & (xs < img.shape[1] - 2)
    ys, xs, vals = ys[keep], xs[keep], vals[keep]
    px = np.empty(len(xs), dtype=float)
    py = np.empty(len(ys), dtype=float)
    pv = np.empty(len(ys), dtype=float)
    for k in range(len(xs)):
        y, x = int(ys[k]), int(xs[k])
        patch = np.maximum(hp[y - 1:y + 2, x - 1:x + 2], 0.0)
        ss = float(patch.sum())
        if ss <= 1e-12:
            px[k], py[k], pv[k] = float(x), float(y), 0.0
        else:
            yy, xx = np.mgrid[y - 1:y + 2, x - 1:x + 2].astype(float)
            px[k] = float((patch * xx).sum() / ss)
            py[k] = float((patch * yy).sum() / ss)
            pv[k] = float(hp[y, x])
    return px, py, pv


def _particle_half(X, Y, G, iu, iv, W=64):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n0, n1 = X.shape
    W = min(int(W), n0, n1)
    k0 = (n0 - W) // 2
    k1 = (n1 - W) // 2
    xa = X[k0:k0 + W, k1:k1 + W].copy()
    xb = Y[k0:k0 + W, k1:k1 + W].copy()
    if G is not None:
        gg = np.asarray(G, dtype=float)[k0:k0 + W, k1:k1 + W]
        xa -= gg
        xb -= gg

    px, py, _ = _peaks(xa)
    qx, qy, _ = _peaks(xb)
    if len(px) == 0 or len(qx) == 0:
        return 0.0, 0.0, 0, 9.0

    c = (W - 1) * 0.5
    # Only particles whose predicted destination can remain near the centre.
    sel = (np.abs(px - c) <= 17.0) & (np.abs(py - c) <= 17.0)
    if int(sel.sum()) == 0:
        return 0.0, 0.0, 0, 9.0
    px, py = px[sel], py[sel]

    pdx = px + float(iu)
    pdy = py + float(iv)
    d2 = (qx[None, :] - pdx[:, None]) ** 2 + (qy[None, :] - pdy[:, None]) ** 2
    jbest = np.argmin(d2, axis=1)
    ibest_for_j = np.argmin(d2, axis=0)
    R2 = 2.7 * 2.7

    vx, vy, mids = [], [], []
    for i in range(len(px)):
        j = int(jbest[i])
        if int(ibest_for_j[j]) != i:
            continue
        if float(d2[i, j]) > R2:
            continue
        mx = 0.5 * (px[i] + qx[j])
        my = 0.5 * (py[i] + qy[j])
        if abs(mx - c) <= 5.6 and abs(my - c) <= 5.6:
            vx.append(float(qx[j] - px[i]))
            vy.append(float(qy[j] - py[i]))
            mids.append((mx, my))

    if len(vx) == 0:
        # A small expansion is allowed, but not across the whole window.
        for i in range(len(px)):
            j = int(jbest[i])
            if int(ibest_for_j[j]) != i or float(d2[i, j]) > R2:
                continue
            mx = 0.5 * (px[i] + qx[j])
            my = 0.5 * (py[i] + qy[j])
            if abs(mx - c) <= 8.5 and abs(my - c) <= 8.5:
                vx.append(float(qx[j] - px[i]))
                vy.append(float(qy[j] - py[i]))
                mids.append((mx, my))

    if len(vx) == 0:
        return 0.0, 0.0, 0, 9.0
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)
    u = float(vx.mean())
    v = float(vy.mean())
    spread = float(np.sqrt(np.mean((vx - u) ** 2 + (vy - v) ** 2)))
    return u, v, int(len(vx)), spread


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    if _masked(A, B, G):
        _S["stage"] = 0
        _S["raw"] = None
        return 0.0, 0.0

    stage = int(_S.get("stage", 0))

    if stage == 0:
        _S["raw"] = (A, B, G)
        try:
            fu, fv, qf = _flow(A, B, G, 72, fast=False, quad=False)
        except Exception:
            fu, fv, qf = 0.0, 0.0, -1.0
        if not (np.isfinite(fu) and np.isfinite(fv)):
            fu, fv, qf = 0.0, 0.0, -1.0
        _S["F"] = (float(fu), float(fv))
        _S["qF"] = float(qf)
        _S["stage"] = 1
        return 0.0, 0.0

    if stage == 1:
        raw = _S.get("raw")
        if raw is None:
            _S["stage"] = 0
            return 0.0, 0.0
        A0, B0, G0 = raw
        a, b = A, B
        Fu, Fv = _S.get("F", (0.0, 0.0))
        qF = float(_S.get("qF", -1.0))

        try:
            c1 = _pair_sum(A0, B0, a, b, G0, 64)
        except Exception:
            c1 = (0.0, 0.0, 9.0, -1.0, 0.0, 0.0, 0.0, 0.0)
        c1u, c1v, d1, q1, h1u, h1v, h2u, h2v = c1

        k0 = (A0.shape[0] - 64) // 2
        k1 = (A0.shape[1] - 64) // 2
        sl = (slice(k0, k0 + 64), slice(k1, k1 + 64))
        gc = G0[sl]
        eA = float(np.mean((A0[sl] - gc) ** 2))
        eB = float(np.mean((B0[sl] - gc) ** 2))
        ea = float(np.mean((a[sl] - gc) ** 2))
        eb = float(np.mean((b[sl] - gc) ** 2))
        scale = float(np.var(gc)) + 1e-12
        ratio = (ea + eb) / (eA + eB + 0.015 * scale + 1e-9)
        warped_bg = (ea + eb) > 2.0 * (eA + eB) + 0.018 * scale

        dist1F = _norm(c1u - Fu, c1v - Fv)
        score1 = d1 + 0.40 * (1.0 - q1) + 0.25 * dist1F
        if warped_bg:
            score1 += 0.22

        ok1 = (np.isfinite(c1u) and np.isfinite(c1v) and
               np.isfinite(d1) and np.isfinite(q1))
        best_u, best_v, best_d, best_q = c1u, c1v, d1, q1
        bh1u, bh1v, bh2u, bh2v = h1u, h1v, h2u, h2v
        best_score = score1
        mode = "g"
        have_best = ok1

        do_raw = (warped_bg or ratio > 1.65 or d1 > 0.32 or
                  q1 < 0.40 or dist1F > 0.50 or not ok1)
        if do_raw:
            try:
                c2 = _pair_sum(A0, B0, a, b, None, 64)
                c2u, c2v, d2, q2, r1u, r1v, r2u, r2v = c2
                dist2F = _norm(c2u - Fu, c2v - Fv)
                score2 = d2 + 0.40 * (1.0 - q2) + 0.25 * dist2F
                if not warped_bg and ratio < 1.45:
                    score2 += 0.18
                ok2 = (np.isfinite(c2u) and np.isfinite(c2v) and
                       np.isfinite(d2) and np.isfinite(q2))
                if ok2:
                    dc = _norm(c2u - c1u, c2v - c1v) if ok1 else 9.0
                    if ok1 and dc < 0.24 and abs(score2 - score1) < 0.35:
                        w1 = 1.0 / (0.06 + max(score1, 0.0)) ** 2
                        w2 = 1.0 / (0.06 + max(score2, 0.0)) ** 2
                        ww = w1 + w2 + 1e-12
                        best_u = (w1 * c1u + w2 * c2u) / ww
                        best_v = (w1 * c1v + w2 * c2v) / ww
                        bh1u = (w1 * h1u + w2 * r1u) / ww
                        bh1v = (w1 * h1v + w2 * r1v) / ww
                        bh2u = (w1 * h2u + w2 * r2u) / ww
                        bh2v = (w1 * h2v + w2 * r2v) / ww
                        best_d = 0.5 * (d1 + d2) + 0.22 * dc
                        best_q = (w1 * q1 + w2 * q2) / ww
                        best_score = min(score1, score2)
                        mode = "mix"
                        have_best = True
                    elif (not have_best) or score2 < score1:
                        best_u, best_v = c2u, c2v
                        bh1u, bh1v, bh2u, bh2v = r1u, r1v, r2u, r2v
                        best_d, best_q = d2, q2
                        best_score = score2
                        mode = "raw"
                        have_best = True
            except Exception:
                pass

        Guse = G0 if mode in ("g", "mix") else None

        # Initial pair disagreement: average the pair estimates rather than
        # letting a bimodal shear step pull both local fits to one side.
        if have_best and _norm(bh1u - bh2u, bh1v - bh2v) > 0.40:
            au = 0.5 * (bh1u + bh2u)
            av = 0.5 * (bh1v + bh2v)
            i1u, i1v, i2u, i2v = au, av, au, av
        else:
            i1u, i1v, i2u, i2v = bh1u, bh1v, bh2u, bh2v

        # Local translation over the true central 10x10 box.
        lu = lv = 0.0
        ld = 9.0
        lq = -1.0
        lcond = 0.0
        lok = False
        try:
            q11, q12, qq1, cc1 = _local_trans(A0, a, Guse, i1u, i1v, 36, 5.0)
            q21, q22, qq2, cc2 = _local_trans(b, B0, Guse, i2u, i2v, 36, 5.0)
            lu, lv = float(q11 + q21), float(q12 + q22)
            ld = _norm(q11 - q21, q12 - q22)
            lq = 0.5 * (qq1 + qq2)
            lcond = min(cc1, cc2)
            lok = (np.isfinite(lu) and np.isfinite(lv) and
                   np.isfinite(ld) and np.isfinite(lq) and
                   _norm(lu, lv) < 11.5 and ld < 1.25 and
                   lq > 0.08 and lcond > 0.0035)
        except Exception:
            lok = False

        # Mutual-nearest particle vectors in the central box.
        pu = pv = 0.0
        pc = 0
        pdiff = 9.0
        pok = False
        try:
            pred_u = 0.5 * lu if lok else 0.5 * (bh1u + bh2u)
            pred_v = 0.5 * lv if lok else 0.5 * (bh1v + bh2v)
            p1u, p1v, n1, sp1 = _particle_half(A0, a, Guse, pred_u, pred_v, 64)
            p2u, p2v, n2, sp2 = _particle_half(b, B0, Guse, pred_u, pred_v, 64)
            pu, pv = float(p1u + p2u), float(p1v + p2v)
            pc = int(n1 + n2)
            pdiff = _norm(p1u - p2u, p1v - p2v)
            pok = (pc >= 3 and n1 >= 1 and n2 >= 1 and
                   np.isfinite(pu) and np.isfinite(pv) and
                   _norm(pu, pv) < 11.5 and pdiff < 1.15)
        except Exception:
            pok = False

        # Start from the robust global half-warp result, then replace it by the
        # sharper central evidence when that evidence is consistent.
        tu, tv = float(best_u), float(best_v)
        half_ok = (have_best and
                   np.isfinite(tu) and np.isfinite(tv) and
                   _norm(tu, tv) < 11.5 and
                   best_d < 1.35 and best_q > -0.22)

        if lok:
            conf = float(np.clip((lq - 0.12) / 0.50, 0.0, 1.0))
            conf *= float(np.clip((1.25 - ld) / 0.90, 0.0, 1.0))
            conf *= float(np.clip((lcond - 0.002) / 0.018, 0.0, 1.0))
            dl = _norm(lu - tu, lv - tv)
            wl = 0.90 * conf
            if half_ok:
                if best_d > 0.45 and ld < 0.35:
                    wl = max(wl, 0.94)
                if dl > 1.10 and not (conf > 0.72 and ld < 0.32):
                    wl *= 0.35
            else:
                if conf > 0.50 and ld < 0.45:
                    wl = max(wl, 0.90)
                else:
                    wl *= 0.5
            if wl > 0.015:
                tu = (1.0 - wl) * tu + wl * lu
                tv = (1.0 - wl) * tv + wl * lv
                best_d = min(best_d, 0.55 * best_d + 0.45 * ld) if half_ok else ld
                best_q = max(best_q, lq) if half_ok else lq
                half_ok = True

        if pok:
            confp = float(np.clip((pc - 1.0) / 5.0, 0.0, 1.0))
            confp *= float(np.clip((1.15 - pdiff) / 0.75, 0.0, 1.0))
            if lok:
                # Agreement with the local box makes the particle mean safer.
                agree = _norm(pu - lu, pv - lv)
                if agree < 0.40:
                    wp = 0.55 * confp
                    tu = (1.0 - wp) * tu + wp * pu
                    tv = (1.0 - wp) * tv + wp * pv
                elif pc >= 7 and pdiff < 0.42 and confp > 0.60:
                    # Dense central box with a genuine shear split: particle
                    # averaging is the more faithful spatial mean.
                    wp = 0.62 * confp
                    tu = (1.0 - wp) * tu + wp * pu
                    tv = (1.0 - wp) * tv + wp * pv
            else:
                if pc >= 4 and confp > 0.35:
                    wp = 0.75 * confp
                    tu = (1.0 - wp) * tu + wp * pu
                    tv = (1.0 - wp) * tv + wp * pv
                    best_d = min(best_d, pdiff) if half_ok else pdiff
                    best_q = max(best_q, 0.30) if half_ok else 0.30
                    half_ok = True

        if not half_ok:
            # Raw absolute flow is safer than subtracting a spurious residual.
            tu, tv = float(Fu), float(Fv)

        if not (np.isfinite(tu) and np.isfinite(tv)):
            tu = tv = 0.0
        mag = _norm(tu, tv)
        if mag > 12.0:
            s = 12.0 / (mag + 1e-12)
            tu *= s
            tv *= s

        _S["w"] = (float(tu), float(tv))
        _S["stage"] = 2
        return float(-tu), float(-tv)

    if stage == 2:
        wu, wv = _S.get("w", (0.0, 0.0))
        _S["stage"] = 3
        return float(wu), float(wv)

    _S["stage"] = 0
    _S["raw"] = None
    return 0.0, 0.0
