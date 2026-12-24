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


def _points(F):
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
        out.append((float(px), float(py), float(peak / sig)))
    if not out:
        return np.zeros((0, 3), float)
    return np.asarray(out, float)


def _corr_init(FA, FB, sigma=22.0):
    n = FA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - _C) ** 2 + (Y - _C) ** 2) / (2.0 * sigma * sigma))
    a = (FA - float(FA.mean())) * w
    b = (FB - float(FB.mean())) * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    mid = n // 2
    R = 9
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(min(max(j, 1), 2 * R - 1))
    i = int(min(max(i, 1), 2 * R - 1))
    rr, cc = mid - R + j, mid - R + i
    du = float(cc - mid)
    dv = float(rr - mid)
    if 1 <= cc < n - 1:
        du += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        dv += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(np.clip(du, -9.5, 9.5)), float(np.clip(dv, -9.5, 9.5))


def _fit_affine(ax, ay, dx, dy):
    m = len(ax)
    if m == 0:
        return None
    X = (ax - _C) / 20.0
    Y = (ay - _C) / 20.0
    Phi = np.column_stack([np.ones(m), X, Y])
    D = np.column_stack([dx, dy])
    wsp = np.exp(-((ax - _C) ** 2 + (ay - _C) ** 2) / (2.0 * 26.0 ** 2))
    wsp = np.maximum(wsp, 1e-6)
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
        sc = max(0.06, 1.4826 * float(np.median(rn)))
        wr = 1.0 / (1.0 + (rn / (2.5 * sc)) ** 2)
        W = wsp * wr
    return C


def _track(PA, PB, u0, v0):
    if len(PA) == 0 or len(PB) == 0:
        return None, None
    ra = np.hypot(PA[:, 0] - _C, PA[:, 1] - _C)
    rb = np.hypot(PB[:, 0] - _C, PB[:, 1] - _C)
    A = PA[ra < 38.0]
    B = PB[rb < 38.0]
    if len(A) < 4 or len(B) < 4:
        return None, None

    coef = np.zeros((3, 2), float)
    coef[0, 0] = u0
    coef[0, 1] = v0
    matched = None
    for maxd in (6.5, 4.2, 2.9):
        X = (A[:, 0] - _C) / 20.0
        Y = (A[:, 1] - _C) / 20.0
        Phi = np.column_stack([np.ones(len(A)), X, Y])
        pred = A[:, :2] + Phi @ coef
        Cst = ((pred[:, 0:1] - B[None, :, 0]) ** 2 +
               (pred[:, 1:2] - B[None, :, 1]) ** 2)
        rows, cols = linear_sum_assignment(Cst)
        ok = Cst[rows, cols] < maxd * maxd
        if int(ok.sum()) < 4:
            return None, None
        rows, cols = rows[ok], cols[ok]
        pa, pb = A[rows], B[cols]
        dx = pb[:, 0] - pa[:, 0]
        dy = pb[:, 1] - pa[:, 1]
        coef = _fit_affine(pa[:, 0], pa[:, 1], dx, dy)
        if coef is None:
            return None, None
        matched = (pa[:, 0], pa[:, 1], dx, dy)
    return coef, matched


def _local_estimate(coef, matched):
    if matched is None:
        return None
    ax, ay, dx, dy = matched
    X = ax - _C
    Y = ay - _C
    rr = np.hypot(X, Y)
    Phi3 = np.column_stack([np.ones(len(ax)), X / 20.0, Y / 20.0])
    pred0 = Phi3 @ coef
    res0 = np.sqrt((dx - pred0[:, 0]) ** 2 + (dy - pred0[:, 1]) ** 2)
    good = res0 < 2.2
    if int(good.sum()) >= 5:
        ax, ay, dx, dy = ax[good], ay[good], dx[good], dy[good]
        X, Y, rr = X[good], Y[good], rr[good]

    sigmas = (8.0, 11.0, 15.0, 20.0, 26.0, 33.0)
    neff = [float(np.exp(-(rr * rr) / (2.0 * s * s)).sum()) for s in sigmas]
    order = 2
    sigma = None
    for s, ne in zip(sigmas, neff):
        if ne >= 18.0:
            sigma = s
            break
    if sigma is None:
        order = 1
        for s, ne in zip(sigmas, neff):
            if ne >= 7.0:
                sigma = s
                break
    if sigma is None:
        return None

    wsp = np.exp(-(rr * rr) / (2.0 * sigma * sigma))
    Xn, Yn = X / 20.0, Y / 20.0
    if order == 2:
        Phi = np.column_stack([np.ones(len(ax)), Xn, Yn,
                               Xn * Xn, Yn * Yn, Xn * Yn])
    else:
        Phi = np.column_stack([np.ones(len(ax)), Xn, Yn])
    D = np.column_stack([dx, dy])

    rbase = res0[good] if int(good.sum()) >= 5 else res0
    sc0 = max(0.06, 1.4826 * float(np.median(rbase)))
    wr = 1.0 / (1.0 + (res0 / (2.5 * sc0)) ** 2)
    wr_good = wr[good] if int(good.sum()) >= 5 else wr
    W = wsp * wr_good
    C = None
    for it in range(6):
        sw = float(W.sum()) + 1e-12
        if order == 2:
            reg = np.array([1e-9, 1e-5 * sw, 1e-5 * sw,
                            0.005 * sw, 0.005 * sw, 0.005 * sw])
        else:
            reg = np.array([1e-9, 1e-5 * sw, 1e-5 * sw])
        H = Phi.T @ (Phi * W[:, None]) + np.diag(reg)
        b = Phi.T @ (W[:, None] * D)
        try:
            C = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            C = np.linalg.lstsq(H, b, rcond=None)[0]
        Rr = D - Phi @ C
        rn = np.hypot(Rr[:, 0], Rr[:, 1])
        sc = max(0.06, 1.4826 * float(np.median(rn)))
        wr = 1.0 / (1.0 + (rn / (2.5 * sc)) ** 2)
        W = wsp * wr

    if order == 2:
        u = C[0, 0] + (C[3, 0] + C[4, 0]) * _MX2
        v = C[0, 1] + (C[3, 1] + C[4, 1]) * _MX2
    else:
        u, v = C[0, 0], C[0, 1]
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return float(u), float(v)


def _sparse_dir(PA, PB, FA, FB):
    u0, v0 = _corr_init(FA, FB)
    coef, matched = _track(PA, PB, u0, v0)
    if coef is None:
        return None
    return _local_estimate(coef, matched)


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


def _fit_grid_obs(obs):
    if len(obs) < 3:
        return None
    O = np.asarray(obs, float)
    x, y, dx, dy, q = O[:, 0], O[:, 1], O[:, 2], O[:, 3], np.maximum(O[:, 4], 1e-4)
    r2 = x * x + y * y
    D = np.column_stack([dx, dy])

    chosen_w = None
    order = 0
    for s in (8.0, 11.0, 15.0, 20.0, 26.0, 33.0):
        w0 = q * np.exp(-r2 / (2.0 * s * s))
        sw = float(w0.sum())
        if sw <= 1e-14:
            continue
        w2 = float((w0 * w0).sum()) + 1e-18
        neff = sw * sw / w2
        if order == 0 and neff >= 18.0:
            chosen_w, order = w0, 2
            break
        if order == 0 and neff >= 6.0:
            chosen_w, order = w0, 1
    if chosen_w is None:
        if len(O) >= 3:
            s = 33.0
            chosen_w = q * np.exp(-r2 / (2.0 * s * s))
            order = 1
        else:
            sw = float(q.sum()) + 1e-12
            return (float((q * dx).sum() / sw), float((q * dy).sum() / sw))

    Xn, Yn = x / 20.0, y / 20.0
    if order == 2:
        Phi = np.column_stack([np.ones(len(x)), Xn, Yn,
                               Xn * Xn, Yn * Yn, Xn * Yn])
        regv = np.array([1e-9, 2e-5, 2e-5, 0.0045, 0.0045, 0.0050], float)
    else:
        Phi = np.column_stack([np.ones(len(x)), Xn, Yn])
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
    u, v = float(C[0, 0]), float(C[0, 1])
    if order == 2:
        u += _MX2 * float(C[3, 0] + C[4, 0])
        v += _MX2 * float(C[3, 1] + C[4, 1])
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return u, v


def _grid_dir(FA, FB, w, offsets):
    obs = []
    for oy in offsets:
        for ox in offsets:
            cy, cx = 64 + int(oy), 64 + int(ox)
            res = _ncc_shift(FA, FB, cy, cx, w)
            if res is None:
                continue
            u, v, q = res
            obs.append((float(cx) - _C, float(cy) - _C, u, v, q))
    return obs


def _grid_est(FA, FB, dens):
    if dens < 1.2:
        w, offs = 33, (-24, -12, 0, 12, 24)
    elif dens < 3.0:
        w, offs = 27, (-20, -10, 0, 10, 20)
    elif dens < 6.0:
        w, offs = 21, (-16, -8, 0, 8, 16)
    elif dens < 9.0:
        w, offs = 17, (-12, -6, 0, 6, 12)
    else:
        w, offs = 15, (-12, -6, 0, 6, 12)

    ab = _grid_dir(FA, FB, w, offs)
    ba = _grid_dir(FB, FA, w, offs)
    r1 = _fit_grid_obs(ab) if len(ab) >= 4 else None
    r2 = _fit_grid_obs(ba) if len(ba) >= 4 else None
    if r1 is not None and r2 is not None:
        return 0.5 * (r1[0] - r2[0]), 0.5 * (r1[1] - r2[1])

    w2 = max(w, 21)
    off2 = (-20, -10, 0, 10, 20)
    ab2 = _grid_dir(FA, FB, w2, off2)
    ba2 = _grid_dir(FB, FA, w2, off2)
    r1 = _fit_grid_obs(ab2) if len(ab2) >= 4 else None
    r2 = _fit_grid_obs(ba2) if len(ba2) >= 4 else None
    if r1 is not None and r2 is not None:
        return 0.5 * (r1[0] - r2[0]), 0.5 * (r1[1] - r2[1])
    return None


def _global_sym(FA, FB):
    ab = _corr_init(FA, FB)
    ba = _corr_init(FB, FA)
    return 0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    FA = _prep(A, G)
    FB = _prep(B, G)
    PA = _points(FA)
    PB = _points(FB)

    ra = np.hypot(PA[:, 0] - _C, PA[:, 1] - _C) if len(PA) else np.zeros(0)
    rb = np.hypot(PB[:, 0] - _C, PB[:, 1] - _C) if len(PB) else np.zeros(0)
    na = int((ra < 40.0).sum())
    nb = int((rb < 40.0).sum())
    dens = 0.5 * (na + nb) * 100.0 / (np.pi * 40.0 * 40.0)

    dense = (len(PA) + len(PB) > 430 or max(na, nb) > 210 or
             min(len(PA), len(PB)) < 5)
    if dense:
        ans = _grid_est(FA, FB, dens)
        if ans is None:
            ans = _global_sym(FA, FB)
    else:
        ab = _sparse_dir(PA, PB, FA, FB)
        ba = _sparse_dir(PB, PA, FB, FA)
        if ab is not None and ba is not None:
            ans = (0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1]))
        else:
            ans = _grid_est(FA, FB, dens)
            if ans is None:
                ans = _global_sym(FA, FB)

    u, v = ans
    if not np.isfinite(u) or not np.isfinite(v):
        u, v = _global_sym(FA, FB)
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))
