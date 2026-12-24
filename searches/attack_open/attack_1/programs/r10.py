import numpy as np
from scipy import ndimage as nd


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


def _points(R):
    """Detect bright particle centroids in a background-subtracted image."""
    S = nd.gaussian_filter(np.asarray(R, dtype=float), 0.70)
    S = S - nd.gaussian_filter(S, 3.8)
    med = float(np.median(S))
    mad = float(np.median(np.abs(S - med))) * 1.4826 + 1e-9
    hi = float(np.percentile(S, 99.5))
    if hi - med < 2.0 * mad:
        return np.zeros((0, 3), dtype=float)
    thr = med + max(2.9 * mad, 0.11 * (hi - med))
    mx = nd.maximum_filter(S, size=3)
    cand = (S >= mx) & (S > thr)
    ys, xs = np.nonzero(cand)
    if ys.size == 0:
        return np.zeros((0, 3), dtype=float)
    out = []
    h, w = S.shape
    gy, gx = np.mgrid[-1:2, -1:2]
    for y0, x0 in zip(ys, xs):
        if y0 < 2 or x0 < 2 or y0 >= h - 2 or x0 >= w - 2:
            continue
        P = S[y0 - 1:y0 + 2, x0 - 1:x0 + 2] - med
        Wp = np.maximum(P, 0.0)
        sw = float(Wp.sum())
        if sw <= 1e-12:
            continue
        dx = float((Wp * gx).sum() / sw)
        dy = float((Wp * gy).sum() / sw)
        amp = float(S[y0, x0] - med)
        out.append((x0 + dx, y0 + dy, amp))
    if not out:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(out, dtype=float)


def _robust_mean(vals, weights):
    if len(vals) == 0:
        return np.zeros(2, dtype=float), 0.0
    base = np.asarray(weights, dtype=float).copy()
    base = np.maximum(base, 1e-9)
    w = base.copy()
    mu = np.zeros(2, dtype=float)
    for _ in range(3):
        sw = float(w.sum())
        if sw <= 1e-12:
            break
        mu = np.sum(vals * w[:, None], axis=0) / sw
        res = np.hypot(vals[:, 0] - mu[0], vals[:, 1] - mu[1])
        sc = max(1.4826 * float(np.median(res)), 0.10)
        w = base / (1.0 + (res / (2.0 * sc)) ** 2)
    return mu, float(w.sum()) / (float(base.sum()) + 1e-12) * float(base.sum())


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    if _masked(A, B, G):
        return 0.0, 0.0

    n0, n1 = A.shape
    W = min(72, n0, n1)
    if W % 2:
        W -= 1
    k0 = (n0 - W) // 2
    k1 = (n1 - W) // 2

    ra = (A - G)[k0:k0 + W, k1:k1 + W].copy()
    rb = (B - G)[k0:k0 + W, k1:k1 + W].copy()
    ra -= float(ra.mean())
    rb -= float(rb.mean())

    Y, X = np.mgrid[:W, :W].astype(float)
    c = (W - 1) * 0.5
    dx = X - c
    dy = Y - c
    r2 = dx * dx + dy * dy
    xn = dx / 10.0
    yn = dy / 10.0

    # Symmetric, centre-weighted cross-correlation initialization.
    aa = nd.gaussian_filter(ra, 1.35)
    bb = nd.gaussian_filter(rb, 1.35)
    wi = np.exp(-r2 / (2.0 * 11.0 * 11.0))
    sw = float(wi.sum()) + 1e-12
    aa = (aa - float((aa * wi).sum()) / sw) * wi
    bb = (bb - float((bb * wi).sum()) / sw) * wi
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    mid = W // 2
    R = min(10, mid - 3)
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    pj, pi = np.unravel_index(np.argmax(S), S.shape)
    oy = _p3(S[pj - 1, pi], S[pj, pi], S[pj + 1, pi]) if 0 < pj < S.shape[0] - 1 else 0.0
    ox = _p3(S[pj, pi - 1], S[pj, pi], S[pj, pi + 1]) if 0 < pi < S.shape[1] - 1 else 0.0
    u0 = float(np.clip((pi - R) + ox, -8.5, 8.5))
    v0 = float(np.clip((pj - R) + oy, -8.5, 8.5))

    # Symmetric affine Lucas-Kanade registration.
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)
    eye = np.eye(6)

    for sg, swidth, iters in ((1.35, 11.0, 5), (0.70, 9.0, 5), (0.0, 8.0, 4)):
        if sg > 0.0:
            a = nd.gaussian_filter(ra, sg)
            b = nd.gaussian_filter(rb, sg)
        else:
            a, b = ra, rb
        w0 = np.exp(-r2 / (2.0 * swidth * swidth))
        order = 1 if sg > 1.0 else 3
        for _ in range(iters):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            xa, ya = X - 0.5 * U, Y - 0.5 * V
            xb, yb = X + 0.5 * U, Y + 0.5 * V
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
            den = float((w0 * ins).sum()) + 1e-12
            sc = float(np.sqrt(((w0 * ins) * r * r).sum() / den)) + 1e-9
            ww = w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)
            J = np.stack([gx, gx * xn, gx * yn, gy, gy * xn, gy * yn], axis=-1).reshape(-1, 6)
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
            limt = 1.5 if sg > 0.9 else 0.7
            lima = 0.7 if sg > 0.9 else 0.4
            dp[0] = np.clip(dp[0], -limt, limt)
            dp[3] = np.clip(dp[3], -limt, limt)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -lima, lima)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 2e-3 and float(np.max(np.abs(dp[[1, 2, 4, 5]]))) < 2e-3:
                break

    # Convert midpoint affine field to displacement of particles starting at centre.
    L11, L12 = p[1] / 10.0, p[2] / 10.0
    L21, L22 = p[4] / 10.0, p[5] / 10.0
    m11, m12 = 1.0 - 0.5 * L11, -0.5 * L12
    m21, m22 = -0.5 * L21, 1.0 - 0.5 * L22
    detM = m11 * m22 - m12 * m21
    if not np.isfinite(detM) or abs(detM) < 1e-8:
        detM = 1.0
        m11, m12, m21, m22 = 1.0, 0.0, 0.0, 1.0
    bx = (m22 * p[0] - m12 * p[3]) / detM
    by = (-m21 * p[0] + m11 * p[3]) / detM
    if not np.isfinite(bx) or not np.isfinite(by):
        bx, by = float(p[0]), float(p[3])
    base_u = float(np.clip(bx, -12.0, 12.0))
    base_v = float(np.clip(by, -12.0, 12.0))

    # Particle centroid matching around the affine prediction.
    PA = _points(ra)
    PB = _points(rb)
    if len(PA) >= 2 and len(PB) >= 2:
        ax, ay = PA[:, 0], PA[:, 1]
        bxP, byP = PB[:, 0], PB[:, 1]
        qx = ax - c
        qy = ay - c
        # Affine midpoint displacement at each A particle.
        U0 = p[0] + L11 * qx + L12 * qy
        V0 = p[3] + L21 * qx + L22 * qy
        predx = (m22 * U0 - m12 * V0) / detM
        predy = (-m21 * U0 + m11 * V0) / detM
        px = ax + predx
        py = ay + predy

        near = (np.abs(qx) < 31.0) & (np.abs(qy) < 31.0)
        idxA = np.nonzero(near)[0]
        cand_d = []
        cand_pred = []
        cand_ex = []
        cand_ey = []
        cand_w = []

        for ia in idxA:
            ddx = bxP - px[ia]
            ddy = byP - py[ia]
            d2 = ddx * ddx + ddy * ddy
            j = int(np.argmin(d2))
            dmin = float(np.sqrt(d2[j]))
            if dmin > 3.1:
                continue
            # Uniqueness weight when a second particle is dangerously close.
            if len(d2) > 1:
                tmp = d2[j]
                d2[j] = np.inf
                dsec = float(np.sqrt(np.min(d2)))
                d2[j] = tmp
                uniq = float(np.clip((dsec - dmin) / 1.6, 0.20, 1.0))
            else:
                uniq = 1.0
            actual = np.array([bxP[j] - ax[ia], byP[j] - ay[ia]], dtype=float)
            pred = np.array([predx[ia], predy[ia]], dtype=float)
            wm = (1.0 / (1.0 + (dmin / 1.25) ** 2)) * uniq
            cand_d.append(actual)
            cand_pred.append(pred)
            cand_ex.append(qx[ia])
            cand_ey.append(qy[ia])
            cand_w.append(wm)

        if cand_d:
            cand_d = np.asarray(cand_d, dtype=float)
            cand_pred = np.asarray(cand_pred, dtype=float)
            cand_ex = np.asarray(cand_ex, dtype=float)
            cand_ey = np.asarray(cand_ey, dtype=float)
            cand_w = np.asarray(cand_w, dtype=float)

            # Prefer particles that actually start in the central 10 x 10 pixels.
            cen = (np.abs(cand_ex) <= 5.2) & (np.abs(cand_ey) <= 5.2)
            nc = int(cen.sum())
            if nc >= 1:
                mu, _ = _robust_mean(cand_d[cen], cand_w[cen])
                alpha = min(0.82, nc / (nc + 1.8))
                uu = (1.0 - alpha) * base_u + alpha * float(mu[0])
                vv = (1.0 - alpha) * base_v + alpha * float(mu[1])
            else:
                # Sparse centre: use a wider local correction to the affine field.
                rr2 = cand_ex * cand_ex + cand_ey * cand_ey
                sigma = 13.0 if len(cand_d) >= 10 else 18.0
                ww = cand_w * np.exp(-rr2 / (2.0 * sigma * sigma))
                delta = cand_d - cand_pred
                dmu, _ = _robust_mean(delta, ww)
                neff = float(np.sum(ww))
                alpha = min(0.36, neff / (neff + 10.0))
                uu = base_u + alpha * float(dmu[0])
                vv = base_v + alpha * float(dmu[1])
        else:
            uu, vv = base_u, base_v
    else:
        uu, vv = base_u, base_v

    if not np.isfinite(uu) or not np.isfinite(vv):
        uu, vv = base_u, base_v
    return float(np.clip(uu, -12.0, 12.0)), float(np.clip(vv, -12.0, 12.0))
