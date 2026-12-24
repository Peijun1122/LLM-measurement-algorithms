import numpy as np
from scipy import ndimage as nd
from scipy import signal
from scipy.optimize import linear_sum_assignment

_C = 63.5
_MX2 = 8.25 / 400.0


def _p3(l, c, r):
    d = l - 2.0 * c + r
    if not np.isfinite(d) or d >= -1e-12:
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
    ys, xs = np.where((F == mx) & (F > med + 2.60 * sig))
    if len(ys) == 0:
        return np.zeros((0, 3), float)
    g = np.arange(-2, 3, dtype=float)
    gy, gx = np.meshgrid(g, g, indexing='ij')
    out = []
    for y, x in zip(ys, xs):
        if y < 3 or x < 3 or y >= n - 3 or x >= n - 3:
            continue
        peak = float(F[y, x])
        P = F[y - 2:y + 3, x - 2:x + 3]
        W = np.maximum(P - 0.08 * peak, 0.0)
        sw = float(W.sum())
        if sw > 0.0:
            px = x + float((W * gx).sum() / sw)
            py = y + float((W * gy).sum() / sw)
        else:
            px, py = float(x), float(y)
        st = float(np.clip((peak - med) / sig, 0.5, 6.0))
        out.append((px, py, st))
    if not out:
        return np.zeros((0, 3), float)
    return np.asarray(out, float)


def _corr_init(F1, F2, sigma=22.0):
    n = F1.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - _C) ** 2 + (Y - _C) ** 2) / (2.0 * sigma * sigma))
    a = (F1 - float(F1.mean())) * w
    b = (F2 - float(F2.mean())) * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    mid = n // 2
    R = 10
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(min(max(j, 1), 2 * R - 1))
    i = int(min(max(i, 1), 2 * R - 1))
    rr, cc = mid - R + j, mid - R + i
    u = float(cc - mid)
    v = float(rr - mid)
    if 1 <= cc < n - 1:
        u += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        v += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))


def _fit_affine(ax, ay, dx, dy, base):
    m = len(ax)
    if m == 0:
        return None
    X = (ax - _C) / 20.0
    Y = (ay - _C) / 20.0
    Phi = np.column_stack([np.ones(m), X, Y])
    D = np.column_stack([dx, dy])
    r2 = (ax - _C) ** 2 + (ay - _C) ** 2
    wsp = np.maximum(np.asarray(base, float), 1e-4) * \
        np.exp(-r2 / (2.0 * 26.0 ** 2))
    if m < 4:
        sw = float(wsp.sum()) + 1e-12
        C = np.zeros((3, 2), float)
        C[0] = (wsp[:, None] * D).sum(axis=0) / sw
        return C
    W = wsp.copy()
    C = None
    for it in range(4):
        sw = float(W.sum()) + 1e-12
        H = Phi.T @ (Phi * W[:, None]) + np.diag([1e-9, 1e-5 * sw, 1e-5 * sw])
        b = Phi.T @ (W[:, None] * D)
        try:
            C = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            C = np.linalg.lstsq(H, b, rcond=None)[0]
        if it == 3:
            break
        Rr = D - Phi @ C
        rn = np.hypot(Rr[:, 0], Rr[:, 1])
        sc = max(0.07, 1.4826 * float(np.median(rn)))
        wr = 1.0 / (1.0 + (rn / (2.5 * sc)) ** 2)
        W = wsp * wr
    return C


def _match(Apts, Bpts, pred, maxd):
    if len(Apts) == 0 or len(Bpts) == 0:
        return None
    Cst = ((pred[:, 0:1] - Bpts[None, :, 0]) ** 2 +
           (pred[:, 1:2] - Bpts[None, :, 1]) ** 2)
    rows, cols = linear_sum_assignment(Cst)
    ok = Cst[rows, cols] < maxd * maxd
    if int(ok.sum()) < 3:
        return None
    return Apts[rows[ok]], Bpts[cols[ok]]


def _track_dir(PA, PB, u0, v0):
    if len(PA) < 3 or len(PB) < 3:
        return None
    ra = np.hypot(PA[:, 0] - _C, PA[:, 1] - _C)
    rb = np.hypot(PB[:, 0] - _C, PB[:, 1] - _C)
    A = PA[ra < 45.0]
    B = PB[rb < 57.0]
    if len(A) < 3 or len(B) < 3:
        return None

    C = np.zeros((3, 2), float)
    C[0, 0], C[0, 1] = u0, v0
    matched = None

    for rad, maxd in ((17.0, 5.4), (27.0, 4.2), (37.0, 3.2), (44.0, 2.6)):
        rr = np.hypot(A[:, 0] - _C, A[:, 1] - _C)
        Ap = A[rr <= rad]
        if len(Ap) < 4:
            continue
        Xn = (Ap[:, 0] - _C) / 20.0
        Yn = (Ap[:, 1] - _C) / 20.0
        pred = np.column_stack([
            C[0, 0] + C[1, 0] * Xn + C[2, 0] * Yn,
            C[0, 1] + C[1, 1] * Xn + C[2, 1] * Yn])
        mt = _match(Ap, B, pred, maxd)
        if mt is None:
            continue
        pa, pb = mt
        dx = pb[:, 0] - pa[:, 0]
        dy = pb[:, 1] - pa[:, 1]
        wb = np.clip(np.minimum(pa[:, 2], pb[:, 2]), 0.5, 4.0)
        Cn = _fit_affine(pa[:, 0], pa[:, 1], dx, dy, wb)
        if Cn is None:
            continue
        C = Cn
        matched = (pa, pb, wb)

    if matched is None:
        # Sparse fallback: broad initial search, like the stronger low-density path.
        rad = 39.0
        Ap = A[np.hypot(A[:, 0] - _C, A[:, 1] - _C) <= rad]
        if len(Ap) < 3:
            return None
        pred = np.column_stack([
            np.full(len(Ap), u0), np.full(len(Ap), v0)])
        mt = _match(Ap, B, pred, 6.6)
        if mt is None:
            return None
        pa, pb = mt
        dx = pb[:, 0] - pa[:, 0]
        dy = pb[:, 1] - pa[:, 1]
        wb = np.clip(np.minimum(pa[:, 2], pb[:, 2]), 0.5, 4.0)
        C = _fit_affine(pa[:, 0], pa[:, 1], dx, dy, wb)
        if C is None:
            return None
        matched = (pa, pb, wb)

    pa, pb, wb = matched
    dx = pb[:, 0] - pa[:, 0]
    dy = pb[:, 1] - pa[:, 1]
    Xn = (pa[:, 0] - _C) / 20.0
    Yn = (pa[:, 1] - _C) / 20.0
    px = C[0, 0] + C[1, 0] * Xn + C[2, 0] * Yn
    py = C[0, 1] + C[1, 1] * Xn + C[2, 1] * Yn
    res = np.hypot(dx - px, dy - py)
    pre = 1.0 / (1.0 + (res / 4.0) ** 2)
    # Midpoint coordinates and quality weight.
    mx = pa[:, 0] + 0.5 * dx
    my = pa[:, 1] + 0.5 * dy
    return mx, my, dx, dy, wb * np.maximum(pre, 0.05)


def _locfit(x, y, dx, dy, base):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    dx = np.asarray(dx, float)
    dy = np.asarray(dy, float)
    m = len(x)
    if m == 0:
        return None
    base = np.maximum(np.asarray(base, float), 1e-6)
    r2 = x * x + y * y
    D = np.column_stack([dx, dy])

    chosen_w = None
    order = 0
    for s in (6.5, 8.0, 10.0, 13.0, 17.0, 22.0, 28.0, 36.0):
        w = base * np.exp(-r2 / (2.0 * s * s))
        sw = float(w.sum())
        if sw <= 1e-14:
            continue
        w2 = float((w * w).sum()) + 1e-18
        neff = sw * sw / w2
        mx = float((w * x).sum() / sw)
        my = float((w * y).sum() / sw)
        vx = float((w * (x - mx) ** 2).sum() / sw)
        vy = float((w * (y - my) ** 2).sum() / sw)
        offn = np.hypot(mx, my) / max(s, 1.0)
        if (neff >= 27.0 and vx > (0.085 * s) ** 2 and
                vy > (0.085 * s) ** 2 and offn < 0.92):
            chosen_w, order = w, 2
            break
        if (order == 0 and neff >= 9.0 and
                vx > (0.055 * s) ** 2 and vy > (0.055 * s) ** 2 and
                offn < 1.15):
            chosen_w, order = w, 1

    if chosen_w is None:
        if m >= 3:
            s = 36.0
            chosen_w = base * np.exp(-r2 / (2.0 * s * s))
            order = 1
        else:
            sw = float(base.sum()) + 1e-12
            return (float((base * dx).sum() / sw),
                    float((base * dy).sum() / sw))

    Xn = x / 20.0
    Yn = y / 20.0
    if order == 2:
        Phi = np.column_stack([np.ones(m), Xn, Yn,
                               Xn * Xn, Yn * Yn, Xn * Yn])
        regv = np.array([1e-9, 2e-5, 2e-5,
                         0.0045, 0.0045, 0.0050], float)
    else:
        Phi = np.column_stack([np.ones(m), Xn, Yn])
        regv = np.array([1e-9, 3e-5, 3e-5], float)

    w0 = chosen_w.copy()
    ww = w0.copy()
    C = None
    for it in range(5):
        sw = float(ww.sum()) + 1e-12
        H = Phi.T @ (Phi * ww[:, None]) + np.diag(regv * sw + 1e-12)
        b = Phi.T @ (ww[:, None] * D)
        try:
            C = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            C = np.linalg.lstsq(H, b, rcond=None)[0]
        if it == 4:
            break
        Rr = D - Phi @ C
        rn = np.hypot(Rr[:, 0], Rr[:, 1])
        sc = max(0.06, 1.4826 * float(np.median(rn)))
        ww = w0 / (1.0 + (rn / (2.5 * sc)) ** 2)

    if C is None:
        return None
    u = float(C[0, 0])
    v = float(C[0, 1])
    if order == 2:
        u += _MX2 * float(C[3, 0] + C[4, 0])
        v += _MX2 * float(C[3, 1] + C[4, 1])
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return u, v


def _ls48_sym(FA, FB):
    k = 32
    a = FA[k:96, k:96]
    b = FB[k:96, k:96]
    u0, v0 = 0.0, 0.0
    try:
        ua, va = _corr_init(np.pad(a, 32), np.pad(b, 32), 19.0)
        ub, vb = _corr_init(np.pad(b, 32), np.pad(a, 32), 19.0)
        u0, v0 = 0.5 * (ua - ub), 0.5 * (va - vb)
    except Exception:
        pass

    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = 0.5 * (n - 1)
    x = (X - c) / 10.0
    y = (Y - c) / 10.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    Phi = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y],
                   axis=-1).reshape(-1, 6)
    W0 = np.exp(-r2 / (2.0 * 12.0 ** 2)).reshape(-1)
    p = np.zeros((2, 6), float)
    p[0, 0], p[1, 0] = u0, v0
    for sg in (1.2, 0.0):
        A = nd.gaussian_filter(a, sg) if sg else a
        B = nd.gaussian_filter(b, sg) if sg else b
        for _ in range(4):
            uu = (Phi @ p[0]).reshape(n, n)
            vv = (Phi @ p[1]).reshape(n, n)
            ya, xa = Y - 0.5 * vv, X - 0.5 * uu
            yb, xb = Y + 0.5 * vv, X + 0.5 * uu
            aw = nd.map_coordinates(A, [ya, xa], order=1, mode='nearest')
            bw = nd.map_coordinates(B, [yb, xb], order=1, mode='nearest')
            ay, ax = np.gradient(aw)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = (bw - aw).reshape(-1)
            mask = ((xa >= 0) & (xa <= n - 1) & (ya >= 0) & (ya <= n - 1) &
                    (xb >= 0) & (xb <= n - 1) & (yb >= 0) & (yb <= n - 1))
            wb = W0 * mask.reshape(-1).astype(float)
            sw = float(wb.sum()) + 1e-12
            sc = max(0.06, np.sqrt(float((wb * r * r).sum()) / sw))
            w = wb / (1.0 + (r / (2.3 * sc)) ** 2)
            gxf, gyf = gx.reshape(-1), gy.reshape(-1)
            J = np.hstack([gxf[:, None] * Phi, gyf[:, None] * Phi])
            H = J.T @ (J * w[:, None])
            g = J.T @ (w * r)
            H += np.eye(12) * (2e-3 * float(np.trace(H)) + 1e-12)
            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[6] = np.clip(dp[6], -1.2, 1.2)
            p[0] += dp[:6]
            p[1] += dp[6:]
            if float(np.max(np.abs(dp))) < 1e-3:
                break
    q = 8.25 / 100.0
    u = float(p[0, 0] + q * (p[0, 3] + p[0, 4]))
    v = float(p[1, 0] + q * (p[1, 3] + p[1, 4]))
    return u, v


def _ncc_shift(FA, FB, cy, cx, w, R=9):
    h = w // 2
    n = FA.shape[0]
    s = w + 2 * R
    if (cy - h < 0 or cx - h < 0 or cy - h + w > n or cx - h + w > n or
            cy - h - R < 0 or cx - h - R < 0 or
            cy - h - R + s > n or cx - h - R + s > n):
        return None
    P = FA[cy - h:cy + h + 1, cx - h:cx + h + 1]
    T = P - float(P.mean())
    tn2 = float((T * T).sum())
    if tn2 <= 1e-10:
        return None
    y0, x0 = cy - h - R, cx - h - R
    B = FB[y0:y0 + s, x0:x0 + s]
    corr = signal.fftconvolve(B, T[::-1, ::-1], mode='valid')
    m = 2 * R + 1
    if corr.shape != (m, m):
        return None
    I = np.zeros((s + 1, s + 1), float)
    Q = np.zeros((s + 1, s + 1), float)
    I[1:, 1:] = B.cumsum(0).cumsum(1)
    Q[1:, 1:] = (B * B).cumsum(0).cumsum(1)
    sm = (I[w:s + 1, w:s + 1] - I[0:m, w:s + 1]
          - I[w:s + 1, 0:m] + I[0:m, 0:m])
    sq = (Q[w:s + 1, w:s + 1] - Q[0:m, w:s + 1]
          - Q[w:s + 1, 0:m] + Q[0:m, 0:m])
    varB = sq - sm * sm / float(w * w)
    N = corr / (np.sqrt(tn2 * np.maximum(varB, 1e-12)) + 1e-12)
    j, i = np.unravel_index(np.argmax(N), N.shape)
    j, i = int(j), int(i)
    if j <= 0 or i <= 0 or j >= 2 * R or i >= 2 * R:
        return None
    c0 = float(N[j, i])
    if c0 < 0.11:
        return None
    yy, xx = np.mgrid[:m, :m]
    ring = N[((yy - j) ** 2 + (xx - i) ** 2) >= 9.0]
    if ring.size < 8:
        return None
    med = float(np.median(ring))
    mad = 1.4826 * float(np.median(np.abs(ring - med))) + 1e-6
    snr = (c0 - med) / mad
    if snr < 1.25:
        return None
    sx = _p3(N[j, i - 1], N[j, i], N[j, i + 1])
    sy = _p3(N[j - 1, i], N[j, i], N[j + 1, i])
    u = float(i - R) + sx
    v = float(j - R) + sy
    if abs(u) > 9.2 or abs(v) > 9.2:
        return None
    q = max(c0, 0.04) * min(1.0, snr / 3.5)
    return u, v, float(max(q, 0.01))


def _grid_est(FA, FB, dens):
    if dens < 1.2:
        w, offs = 33, (-24, -12, 0, 12, 24)
    elif dens < 3.0:
        w, offs = 27, (-20, -10, 0, 10, 20)
    elif dens < 6.0:
        w, offs = 21, (-16, -8, 0, 8, 16)
    else:
        w, offs = 17, (-12, -6, 0, 6, 12)

    def one(Fa, Fb):
        obs = []
        for oy in offs:
            for ox in offs:
                cy, cx = 64 + int(oy), 64 + int(ox)
                r = _ncc_shift(Fa, Fb, cy, cx, w)
                if r is not None:
                    u, v, q = r
                    obs.append((float(cx) - _C, float(cy) - _C, u, v, q))
        if len(obs) < 4:
            return None
        O = np.asarray(obs, float)
        return _locfit(O[:, 0], O[:, 1], O[:, 2], O[:, 3], O[:, 4])

    ab = one(FA, FB)
    ba = one(FB, FA)
    if ab is not None and ba is not None:
        return 0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1])
    return None


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    FA = _prep(A, G)
    FB = _prep(B, G)
    PA = _detect(FA)
    PB = _detect(FB)

    ra = np.hypot(PA[:, 0] - _C, PA[:, 1] - _C) if len(PA) else np.zeros(0)
    rb = np.hypot(PB[:, 0] - _C, PB[:, 1] - _C) if len(PB) else np.zeros(0)
    na = int((ra < 42.0).sum())
    nb = int((rb < 42.0).sum())
    dens = 0.5 * (na + nb) * 100.0 / (np.pi * 42.0 * 42.0)

    if min(len(PA), len(PB)) < 4:
        ua, va = _corr_init(FA, FB)
        ub, vb = _corr_init(FB, FA)
        return float(np.clip(0.5 * (ua - ub), -10.5, 10.5)), \
            float(np.clip(0.5 * (va - vb), -10.5, 10.5))

    dense = (na > 235 or nb > 235 or len(PA) + len(PB) > 480)
    if dense:
        ans = _grid_est(FA, FB, dens)
        if ans is None:
            ans = _ls48_sym(FA, FB)
        u, v = ans
    else:
        uA, vA = _corr_init(FA, FB)
        uB, vB = _corr_init(FB, FA)
        fwd = _track_dir(PA, PB, uA, vA)
        rev = _track_dir(PB, PA, uB, vB)

        xs, ys, dxs, dys, ws = [], [], [], [], []
        if fwd is not None:
            xs.append(fwd[0] - _C)
            ys.append(fwd[1] - _C)
            dxs.append(fwd[2])
            dys.append(fwd[3])
            ws.append(fwd[4])
        if rev is not None:
            # Reverse displacement is B->A; midpoint coordinate and forward flow.
            xs.append(rev[0] - _C)
            ys.append(rev[1] - _C)
            dxs.append(-rev[2])
            dys.append(-rev[3])
            ws.append(rev[4])

        ans = None
        if len(xs) > 0:
            x = np.concatenate(xs)
            y = np.concatenate(ys)
            dx = np.concatenate(dxs)
            dy = np.concatenate(dys)
            w = np.concatenate(ws)
            ans = _locfit(x, y, dx, dy, w)

        if ans is None:
            if min(len(PA), len(PB)) >= 5:
                ans = _grid_est(FA, FB, dens)
            if ans is None:
                ua, va = _corr_init(FA, FB)
                ub, vb = _corr_init(FB, FA)
                ans = (0.5 * (ua - ub), 0.5 * (va - vb))
        u, v = ans

    if not np.isfinite(u) or not np.isfinite(v):
        ua, va = _corr_init(FA, FB)
        ub, vb = _corr_init(FB, FA)
        u, v = 0.5 * (ua - ub), 0.5 * (va - vb)
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))
