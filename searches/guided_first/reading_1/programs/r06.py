import numpy as np
from scipy import ndimage as nd

_C = 63.5


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _prep(X, G):
    R = np.asarray(X, float) - np.asarray(G, float)
    return nd.gaussian_filter(R, 0.75) - nd.gaussian_filter(R, 3.0)


def _detect(F):
    n = F.shape[0]
    med = float(np.median(F))
    sig = 1.4826 * float(np.median(np.abs(F - med))) + 1e-9
    mx = nd.maximum_filter(F, size=3, mode='nearest')
    ys, xs = np.where((F == mx) & (F > med + 2.55 * sig))
    if len(ys) == 0:
        return np.zeros((0, 3), float)
    dist = np.hypot(xs - _C, ys - _C)
    ok = (dist <= 44.0) & (ys >= 3) & (xs >= 3) & (ys < n - 3) & (xs < n - 3)
    ys, xs, dist = ys[ok], xs[ok], dist[ok]
    if len(ys) == 0:
        return np.zeros((0, 3), float)
    score = (F[ys, xs] - med) / sig
    if len(ys) > 260:
        q = np.clip(score / 4.0, 0.2, 1.0)
        return np.column_stack([xs.astype(float), ys.astype(float), q])
    g = np.arange(-2, 3, dtype=float)
    gy, gx = np.meshgrid(g, g, indexing='ij')
    out = []
    for y, x, sc in zip(ys, xs, score):
        y, x = int(y), int(x)
        peak = float(F[y, x])
        P = F[y - 2:y + 3, x - 2:x + 3]
        W = np.maximum(P - 0.08 * peak, 0.0)
        s = float(W.sum())
        if s <= 0.0:
            px, py = float(x), float(y)
        else:
            px = x + float((W * gx).sum() / s)
            py = y + float((W * gy).sum() / s)
        q = float(np.clip(sc / 4.0, 0.25, 1.0))
        out.append((px, py, q))
    return np.asarray(out, float)


def _features(P):
    x = (P[:, 0] - _C) / 20.0
    y = (P[:, 1] - _C) / 20.0
    return np.column_stack([np.ones(len(P)), x, y, x * x, y * y, x * y])


def _fit_poly(P, T, W, deg):
    if len(P) < 3:
        return None
    F = _features(P)
    if deg == 1:
        Phi = F[:, :3]
    else:
        Phi = F
    sw = float(W.sum()) + 1e-12
    H = Phi.T @ (Phi * W[:, None])
    b = Phi.T @ (W[:, None] * T)
    if deg == 1:
        reg = np.array([1e-9, 2e-5, 2e-5], float) * sw
    else:
        reg = np.array([1e-9, 1e-5, 1e-5,
                        0.004, 0.004, 0.004], float) * sw
    H = H + np.diag(reg + 1e-12)
    try:
        C = np.linalg.solve(H, b)
    except np.linalg.LinAlgError:
        C = np.linalg.lstsq(H, b, rcond=None)[0]
    out = np.zeros((6, 2), float)
    out[:C.shape[0]] = C
    return out


def _corr_init(FA, FB):
    n = FA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - _C) ** 2 + (Y - _C) ** 2) / (2.0 * 22.0 ** 2))
    a = (FA - FA.mean()) * w
    b = FB - FB.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    mid = n // 2
    R = 9
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    rr, cc = mid - R + j, mid - R + i
    u = float(cc - mid)
    v = float(rr - mid)
    if 1 <= cc < n - 1:
        u += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        v += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def _coarse_field(FA, FB):
    win = np.outer(np.hanning(48), np.hanning(48))
    sw = float(win.sum()) + 1e-12
    pts, vec, ws = [], [], []
    for oy in (-22, 0, 22):
        for ox in (-22, 0, 22):
            cy, cx = 64 + oy, 64 + ox
            a = FA[cy - 24:cy + 24, cx - 24:cx + 24]
            b = FB[cy - 24:cy + 24, cx - 24:cx + 24]
            if a.shape != (48, 48) or b.shape != (48, 48):
                continue
            am = float((a * win).sum() / sw)
            bm = float((b * win).sum() / sw)
            aa = (a - am) * win
            bb = (b - bm) * win
            ea = float((aa * aa).sum()) + 1e-12
            eb = float((bb * bb).sum()) + 1e-12
            C = np.fft.fftshift(
                np.fft.ifft2(np.conj(np.fft.fft2(aa)) *
                             np.fft.fft2(bb)).real)
            mid = 24
            R = 9
            S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
            j, i = np.unravel_index(np.argmax(S), S.shape)
            if j <= 0 or j >= 2 * R or i <= 0 or i >= 2 * R:
                continue
            c0 = float(S[j, i])
            yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
            ring = S[(yy * yy + xx * xx) >= 16.0]
            med = float(np.median(ring))
            mad = 1.4826 * float(np.median(np.abs(ring - med))) + 1e-6
            snr = (c0 - med) / mad
            corr = c0 / np.sqrt(ea * eb)
            if corr < 0.015 or snr < 1.1:
                continue
            du = float(i - R) + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
            dv = float(j - R) + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
            if abs(du) > 9.5 or abs(dv) > 9.5:
                continue
            pts.append((float(cx), float(cy)))
            vec.append((du, dv))
            ws.append(float(max(corr, 0.0) * min(snr, 6.0)))
    if len(pts) < 3:
        u0, v0 = _corr_init(FA, FB)
        C = np.zeros((6, 2), float)
        C[0, 0], C[0, 1] = u0, v0
        return C
    P = np.asarray(pts, float)
    T = np.asarray(vec, float)
    W0 = np.asarray(ws, float)
    if W0.sum() <= 0.0:
        W0[:] = 1.0
    deg = 2 if len(P) >= 5 else 1
    C = _fit_poly(P, T, W0, deg)
    if C is None:
        u0, v0 = _corr_init(FA, FB)
        C = np.zeros((6, 2), float)
        C[0, 0], C[0, 1] = u0, v0
        return C
    for _ in range(2):
        pred = _features(P) @ C
        rn = np.hypot(T[:, 0] - pred[:, 0], T[:, 1] - pred[:, 1])
        sc = max(0.35, min(1.0, 1.4826 * float(np.median(rn))))
        W = W0 / (1.0 + (rn / (2.5 * sc)) ** 2)
        C2 = _fit_poly(P, T, W, deg)
        if C2 is not None:
            C = C2
    return C


def _local_fit(P, T, W):
    if len(P) < 2 or W.sum() <= 1e-12:
        return None
    dx = P[:, 0] - _C
    dy = P[:, 1] - _C
    r2 = dx * dx + dy * dy
    sigmas = (6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 31.0, 38.0, 44.0)
    chosen = None
    order = 0
    for s in sigmas:
        base = W * np.exp(-r2 / (2.0 * s * s))
        sw = float(base.sum())
        if sw <= 1e-12:
            continue
        neff = sw * sw / (float((base * base).sum()) + 1e-12)
        if neff < 6.0:
            continue
        mx = float((base * dx).sum() / sw)
        my = float((base * dy).sum() / sw)
        vx = float((base * (dx - mx) ** 2).sum() / sw)
        vy = float((base * (dy - my) ** 2).sum() / sw)
        off = np.hypot(mx, my)
        if neff >= 20.0 and vx > 5.0 and vy > 5.0 and off < 0.9 * s:
            chosen, order = base, 2
            break
        if neff >= 8.0 and off < 0.9 * s:
            chosen, order = base, 1
            break
    if chosen is None:
        base = W * np.exp(-r2 / (2.0 * 44.0 ** 2))
        if base.sum() <= 1e-12:
            return None
        chosen, order = base, 1
    F = _features(P)
    if order == 2:
        Phi = F
        regv = np.array([1e-9, 1e-5, 1e-5,
                         0.004, 0.004, 0.004], float)
    else:
        Phi = F[:, :3]
        regv = np.array([1e-9, 1e-5, 1e-5], float)

    C = None
    ww = chosen.copy()
    for it in range(5):
        sw = float(ww.sum()) + 1e-12
        H = Phi.T @ (Phi * ww[:, None]) + np.diag(regv * sw + 1e-12)
        b = Phi.T @ (ww[:, None] * T)
        try:
            C = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            C = np.linalg.lstsq(H, b, rcond=None)[0]
        if it == 4:
            break
        R = T - Phi @ C
        rn = np.hypot(R[:, 0], R[:, 1])
        sc = 1.4826 * float(np.median(rn))
        sc = max(0.10, min(0.70, sc))
        ww = chosen / (1.0 + (rn / (2.5 * sc)) ** 2)

    u = float(C[0, 0])
    v = float(C[0, 1])
    if order == 2:
        q = 8.25 / 400.0
        u += q * float(C[3, 0] + C[4, 0])
        v += q * float(C[3, 1] + C[4, 1])
    return u, v


def _ot_direction(PA, PB, FA, FB):
    if len(PA) < 4 or len(PB) < 4:
        return None
    A = PA[:, :2]
    B = PB[:, :2]
    qa = PA[:, 2]
    qb = PB[:, 2]
    C = _coarse_field(FA, FB)
    if C is None:
        return None
    FP = _features(A)
    r2 = (A[:, 0] - _C) ** 2 + (A[:, 1] - _C) ** 2
    wsp = np.exp(-r2 / (2.0 * 42.0 ** 2)) + 0.1

    schedule = ((3.5, 5.5, 1), (3.5, 5.5, 1),
                (2.4, 4.2, 2), (2.4, 4.2, 2),
                (1.7, 3.2, 2), (1.7, 3.2, 2),
                (1.25, 2.6, 2), (1.25, 2.6, 2))
    for sg, gate, deg in schedule:
        pred = A + FP @ C
        dx = pred[:, 0:1] - B[None, :, 0]
        dy = pred[:, 1:2] - B[None, :, 1]
        D2 = dx * dx + dy * dy
        K = np.exp(-D2 / (2.0 * sg * sg))
        K[D2 > gate * gate] = 0.0
        K[K < 0.004] = 0.0
        # Entropic one-to-one soft assignment (Sinkhorn scaling).
        rs = K.sum(axis=1)
        if rs.max() <= 0.0:
            continue
        u = np.where(rs > 1e-12, 1.0 / (rs + 1e-12), 0.0)
        P = K * u[:, None]
        for _ in range(2):
            cs = P.sum(axis=0)
            v = np.where(cs > 1e-12, 1.0 / (cs + 1e-12), 0.0)
            P = P * v[None, :]
            rs = P.sum(axis=1)
            u = np.where(rs > 1e-12, 1.0 / (rs + 1e-12), 0.0)
            P = P * u[:, None]
        cs = P.sum(axis=0)
        v = np.where(cs > 1e-12, 1.0 / (cs + 1e-12), 0.0)
        P = P * v[None, :]
        row = P.sum(axis=1)
        sb = P @ B
        T = np.zeros_like(A)
        good = row > 1e-5
        T[good] = sb[good] / row[good, None] - A[good]
        W = row * qa * wsp
        valid = good & (np.abs(T[:, 0]) < 12.0) & (np.abs(T[:, 1]) < 12.0)
        if valid.sum() < 4:
            continue
        C2 = _fit_poly(A[valid], T[valid], W[valid], deg)
        if C2 is not None:
            C = C2

    pred = A + FP @ C
    D2 = ((pred[:, 0:1] - B[None, :, 0]) ** 2 +
          (pred[:, 1:2] - B[None, :, 1]) ** 2)
    idx = np.argmin(D2, axis=1)
    dd = np.sqrt(np.maximum(D2[np.arange(len(A)), idx], 0.0))
    ok = dd < 2.8
    if ok.sum() < 5:
        return None
    if float(np.median(dd[ok])) > 1.85:
        return None
    T = B[idx[ok]] - A[ok]
    W = qa[ok] * qb[idx[ok]]
    return _local_fit(A[ok], T, W)


def _ls48(A, B):
    n = A.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    x = (X - (n - 1) * 0.5) / 10.0
    y = (Y - (n - 1) * 0.5) / 10.0
    r2 = (x * x + y * y) * 100.0
    w = np.exp(-((X - (n - 1) * 0.5) ** 2 +
                 (Y - (n - 1) * 0.5) ** 2) / (2.0 * 8.0 ** 2))
    a = (A - A.mean()) * w
    b = B - B.mean()
    Cc = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    mid = n // 2
    R = 8
    S = Cc[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    rr, cc = mid - R + j, mid - R + i
    u0, v0 = float(cc - mid), float(rr - mid)
    if 1 <= cc < n - 1:
        u0 += _p3(Cc[rr, cc - 1], Cc[rr, cc], Cc[rr, cc + 1])
    if 1 <= rr < n - 1:
        v0 += _p3(Cc[rr - 1, cc], Cc[rr, cc], Cc[rr + 1, cc])
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    for sg, its, s in ((1.5, 6, 6.0), (0.8, 6, 7.0), (0.0, 6, 7.0)):
        aa = nd.gaussian_filter(A, sg) if sg else A
        bb = nd.gaussian_filter(B, sg) if sg else B
        w0 = np.exp(-r2 / (2.0 * s * s))
        ay, ax = np.gradient(aa)
        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy, xx = Y + V, X + U
            bw = nd.map_coordinates(bb, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - aa
            ins = (yy >= 0) & (yy <= n - 1) & (xx >= 0) & (xx <= n - 1)
            sc = np.sqrt((w0 * r * r).sum() / (w0.sum() + 1e-12)) + 1e-9
            W = (w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()
            J = np.stack([gx, gx * x, gx * y, gy,
                          gy * x, gy * y], axis=-1).reshape(-1, 6)
            H = J.T @ (J * W[:, None])
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (W * r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break
    return float(p[0]), float(p[3])


def _dense_sym(A, B):
    k = (A.shape[0] - 48) // 2
    a = np.asarray(A[k:k + 48, k:k + 48], float)
    b = np.asarray(B[k:k + 48, k:k + 48], float)
    ab = _ls48(a, b)
    ba = _ls48(b, a)
    return 0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    FA = _prep(A, G)
    FB = _prep(B, G)
    PA = _detect(FA)
    PB = _detect(FB)

    if len(PA) < 4 or len(PB) < 4:
        return _dense_sym(A, B)

    na = int((np.hypot(PA[:, 0] - _C, PA[:, 1] - _C) < 40.0).sum())
    nb = int((np.hypot(PB[:, 0] - _C, PB[:, 1] - _C) < 40.0).sum())
    if max(na, nb) > 220:
        return _dense_sym(A, B)

    ab = _ot_direction(PA, PB, FA, FB)
    ba = _ot_direction(PB, PA, FB, FA)
    if ab is None or ba is None:
        return _dense_sym(A, B)
    return 0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1])
