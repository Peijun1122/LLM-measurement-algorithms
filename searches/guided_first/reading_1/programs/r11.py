import numpy as np
from scipy import ndimage as nd
from scipy import signal
from scipy.optimize import linear_sum_assignment

_C = 63.5


def _p3(l, c, r):
    d = l - 2.0 * c + r
    if not np.isfinite(d) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _prep(X, G):
    R = np.asarray(X, float) - np.asarray(G, float)
    return nd.gaussian_filter(R, 0.72) - nd.gaussian_filter(R, 2.85)


def _detect(F):
    n = F.shape[0]
    med = float(np.median(F))
    sig = 1.4826 * float(np.median(np.abs(F - med))) + 1e-9
    mx = nd.maximum_filter(F, size=3, mode='nearest')
    ys, xs = np.where((F == mx) & (F > med + 2.65 * sig))
    out = []
    if len(ys) == 0:
        return np.zeros((0, 3), float)
    g = np.arange(-2, 3, dtype=float)
    gy, gx = np.meshgrid(g, g, indexing='ij')
    for y, x in zip(ys, xs):
        if y < 3 or x < 3 or y >= n - 3 or x >= n - 3:
            continue
        peak = float(F[y, x])
        P = F[y - 2:y + 3, x - 2:x + 3]
        W = np.maximum(P - 0.075 * peak, 0.0)
        s = float(W.sum())
        if s <= 0.0:
            px, py = float(x), float(y)
        else:
            px = x + float((W * gx).sum() / s)
            py = y + float((W * gy).sum() / s)
        sc = float(np.clip((peak - med) / sig, 0.4, 8.0))
        out.append((px, py, sc))
    if not out:
        return np.zeros((0, 3), float)
    return np.asarray(out, float)


def _corr_init(FA, FB, sigma=22.0):
    n = FA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - _C) ** 2 + (Y - _C) ** 2) / (2.0 * sigma * sigma))
    a = (FA - float(FA.mean())) * w
    b = (FB - float(FB.mean())) * w
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    mid = n // 2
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
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))


def _eval_poly(C, ax, ay):
    x = (np.asarray(ax, float) - _C) / 20.0
    y = (np.asarray(ay, float) - _C) / 20.0
    if C.shape[0] >= 6:
        u = C[0, 0] + C[1, 0] * x + C[2, 0] * y + \
            C[3, 0] * x * x + C[4, 0] * y * y + C[5, 0] * x * y
        v = C[0, 1] + C[1, 1] * x + C[2, 1] * y + \
            C[3, 1] * x * x + C[4, 1] * y * y + C[5, 1] * x * y
    elif C.shape[0] >= 3:
        u = C[0, 0] + C[1, 0] * x + C[2, 0] * y
        v = C[0, 1] + C[1, 1] * x + C[2, 1] * y
    else:
        u = np.full(np.shape(x), C[0, 0])
        v = np.full(np.shape(x), C[0, 1])
    return np.column_stack([u, v])


def _fit_poly(ax, ay, dx, dy, wbase, order, sigma, robust=True):
    ax = np.asarray(ax, float)
    ay = np.asarray(ay, float)
    dx = np.asarray(dx, float)
    dy = np.asarray(dy, float)
    m = len(ax)
    if m == 0:
        return None
    if order == 2 and m < 7:
        order = 1
    if order == 1 and m < 3:
        order = 0
    X = (ax - _C) / 20.0
    Y = (ay - _C) / 20.0
    r2 = (ax - _C) ** 2 + (ay - _C) ** 2
    w0 = np.asarray(wbase, float) * np.exp(-r2 / (2.0 * sigma * sigma))
    if float(w0.sum()) <= 1e-14:
        w0 = np.asarray(wbase, float) + 1e-9
    D = np.column_stack([dx, dy])
    if order == 2:
        Phi = np.column_stack([np.ones(m), X, Y, X * X, Y * Y, X * Y])
        regv = np.array([1e-9, 2e-5, 2e-5, 0.0035, 0.0035, 0.0040], float)
    elif order == 1:
        Phi = np.column_stack([np.ones(m), X, Y])
        regv = np.array([1e-9, 3e-5, 3e-5], float)
    else:
        sw = float(w0.sum()) + 1e-12
        return np.asarray([(w0[:, None] * D).sum(axis=0) / sw], float)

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
        C = Cc
        if (not robust) or it == 3:
            break
        Rr = D - Phi @ C
        rn = np.hypot(Rr[:, 0], Rr[:, 1])
        sc = max(0.055, 1.4826 * float(np.median(rn)))
        ww = w0 / (1.0 + (rn / (2.4 * sc)) ** 2)
        if float(ww.sum()) <= 1e-14:
            break
    return C


def _match(Apts, Bpts, pred, maxd):
    if len(Apts) == 0 or len(Bpts) == 0:
        return None
    C = ((pred[:, 0:1] - Bpts[None, :, 0]) ** 2 +
         (pred[:, 1:2] - Bpts[None, :, 1]) ** 2)
    rows, cols = linear_sum_assignment(C)
    ok = C[rows, cols] < maxd * maxd
    if int(ok.sum()) < 3:
        return None
    rows, cols = rows[ok], cols[ok]
    return Apts[rows], Bpts[cols]


def _track_dir(PA, PB, FA, FB):
    u0, v0 = _corr_init(FA, FB)
    if len(PA) == 0 or len(PB) == 0:
        return None
    ra = np.hypot(PA[:, 0] - _C, PA[:, 1] - _C)
    rb = np.hypot(PB[:, 0] - _C, PB[:, 1] - _C)
    A = PA[ra < 42.0]
    B = PB[rb < 50.0]
    if len(A) < 5 or len(B) < 5:
        return None

    C = np.zeros((3, 2), float)
    C[0, 0], C[0, 1] = u0, v0
    matched = None

    passes = ((27.0, 8.2, 1), (35.0, 5.0, 1),
              (41.0, 3.1, 2), (41.0, 2.25, 2))
    for rad, maxd, order in passes:
        rr = np.hypot(A[:, 0] - _C, A[:, 1] - _C)
        Ap = A[rr <= rad]
        if len(Ap) < 4:
            return None
        pred = _eval_poly(C, Ap[:, 0], Ap[:, 1])
        mt = _match(Ap, B, pred, maxd)
        if mt is None:
            return None
        pa, pb = mt
        dx = pb[:, 0] - pa[:, 0]
        dy = pb[:, 1] - pa[:, 1]
        wb = np.clip(np.minimum(pa[:, 2], pb[:, 2]), 0.5, 4.0)
        sig = 34.0 if order <= 1 else 30.0
        Cn = _fit_poly(pa[:, 0], pa[:, 1], dx, dy, wb, order, sig)
        if Cn is None:
            return None
        C = Cn
        matched = (pa, pb)
    return C, matched


def _center_fit(obs):
    if obs is None or len(obs) < 3:
        return None
    O = np.asarray(obs, float)
    ax, ay, dx, dy, qw = O[:, 0], O[:, 1], O[:, 2], O[:, 3], O[:, 4]
    qw = np.maximum(qw, 1e-6)
    r2 = (ax - _C) ** 2 + (ay - _C) ** 2

    chosen_s = None
    order = 0
    for s in (8.0, 11.0, 15.0, 20.0, 26.0, 33.0):
        w0 = qw * np.exp(-r2 / (2.0 * s * s))
        sw = float(w0.sum())
        if sw <= 1e-14:
            continue
        neff = sw * sw / (float((w0 * w0).sum()) + 1e-18)
        if neff >= 16.0:
            chosen_s, order = s, 2
            break
        if chosen_s is None and neff >= 6.0:
            chosen_s, order = s, 1
    if chosen_s is None:
        chosen_s, order = 33.0, 1 if len(O) >= 3 else 0

    # Refit with the chosen spatial scale.
    if order == 0:
        w0 = qw * np.exp(-r2 / (2.0 * chosen_s * chosen_s))
        sw = float(w0.sum()) + 1e-12
        return float((w0 * dx).sum() / sw), float((w0 * dy).sum() / sw)

    C = _fit_poly(ax, ay, dx, dy, qw, order, chosen_s, robust=True)
    if C is None:
        return None
    u, v = float(C[0, 0]), float(C[0, 1])
    if order == 2:
        qmean = 8.25 / 400.0
        u += qmean * float(C[3, 0] + C[4, 0])
        v += qmean * float(C[3, 1] + C[4, 1])
    return u, v


def _ncc_pred(FS, FD, cy, cx, w, upred, vpred, R):
    n = FS.shape[0]
    h = w // 2
    s = w + 2 * R
    iu, iv = int(round(upred)), int(round(vpred))

    ty0, tx0 = cy - h, cx - h
    y0, x0 = cy + iv - h - R, cx + iu - h - R
    if (ty0 < 0 or tx0 < 0 or ty0 + w > n or tx0 + w > n or
            y0 < 0 or x0 < 0 or y0 + s > n or x0 + s > n):
        return None

    P = FS[ty0:ty0 + w, tx0:tx0 + w]
    T = P - float(P.mean())
    tn2 = float((T * T).sum())
    if tn2 <= 1e-10:
        return None

    B = FD[y0:y0 + s, x0:x0 + s]
    corr = signal.fftconvolve(B, T[::-1, ::-1], mode='valid')
    if corr.shape != (2 * R + 1, 2 * R + 1):
        return None

    I = np.zeros((s + 1, s + 1), float)
    Q = np.zeros((s + 1, s + 1), float)
    I[1:, 1:] = B.cumsum(0).cumsum(1)
    Q[1:, 1:] = (B * B).cumsum(0).cumsum(1)
    m = 2 * R + 1
    sm = I[w:s + 1, w:s + 1] - I[0:m, w:s + 1] \
        - I[w:s + 1, 0:m] + I[0:m, 0:m]
    sq = Q[w:s + 1, w:s + 1] - Q[0:m, w:s + 1] \
        - Q[w:s + 1, 0:m] + Q[0:m, 0:m]
    varB = sq - sm * sm / float(w * w)
    den = np.sqrt(tn2 * np.maximum(varB, 1e-12)) + 1e-12
    N = corr / den

    j, i = np.unravel_index(np.argmax(N), N.shape)
    if j <= 0 or i <= 0 or j >= 2 * R or i >= 2 * R:
        return None
    c0 = float(N[j, i])
    if c0 < 0.12:
        return None

    yy, xx = np.mgrid[:m, :m]
    ring = N[((yy - j) ** 2 + (xx - i) ** 2) >= 4.5]
    if ring.size >= 6:
        med = float(np.median(ring))
        mad = 1.4826 * float(np.median(np.abs(ring - med))) + 1e-6
        snr = (c0 - med) / mad
    else:
        snr = 2.0
    if snr < 1.1:
        return None

    sx = _p3(N[j, i - 1], N[j, i], N[j, i + 1])
    sy = _p3(N[j - 1, i], N[j, i], N[j + 1, i])
    u = float(iu + (i - R) + sx)
    v = float(iv + (j - R) + sy)
    if abs(u) > 9.5 or abs(v) > 9.5:
        return None
    qual = max(c0, 0.04) * min(1.0, snr / 3.0)
    return u, v, float(max(qual, 0.01))


def _patch_obs(FA, FB, Pts, Cpred, dens):
    if len(Pts) == 0:
        return []
    rr = np.hypot(Pts[:, 0] - _C, Pts[:, 1] - _C)
    sel = Pts[rr < 31.0]
    if len(sel) == 0:
        return []
    order = np.argsort(np.hypot(sel[:, 0] - _C, sel[:, 1] - _C))
    sel = sel[order]
    w = 15 if dens < 2.2 else (11 if dens < 6.5 else 9)
    seen = set()
    obs = []
    for p in sel:
        cx, cy = int(round(p[0])), int(round(p[1]))
        key = (cy, cx)
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > 26:
            break
        pred = _eval_poly(Cpred, np.array([float(cx)]), np.array([float(cy)]))[0]
        res = _ncc_pred(FA, FB, cy, cx, w, float(pred[0]), float(pred[1]), 4)
        if res is None:
            continue
        u, v, q = res
        obs.append((float(cx) - _C, float(cy) - _C, u, v, 2.5 * q))
    return obs


def _fallback_dir(FA, FB, dens):
    u0, v0 = _corr_init(FA, FB)
    if dens < 1.2:
        w = 27
        offs = (-24, -12, 0, 12, 24)
        sig = 18.0
    elif dens < 3.0:
        w = 23
        offs = (-20, -10, 0, 10, 20)
        sig = 16.0
    elif dens < 6.0:
        w = 19
        offs = (-16, -8, 0, 8, 16)
        sig = 14.0
    elif dens < 9.0:
        w = 15
        offs = (-12, -6, 0, 6, 12)
        sig = 12.0
    else:
        w = 13
        offs = (-12, -6, 0, 6, 12)
        sig = 11.0

    obs = []
    for oy in offs:
        for ox in offs:
            cy = 64 + int(oy)
            cx = 64 + int(ox)
            res = _ncc_pred(FA, FB, cy, cx, w, 0.0, 0.0, 9)
            if res is None:
                continue
            u, v, q = res
            obs.append((float(cx) - _C, float(cy) - _C, u, v, q))
    if len(obs) >= 4:
        ans = _center_fit(obs)
        if ans is not None:
            return ans
    return float(u0), float(v0)


def _direction(PA, PB, FA, FB, dens, dense):
    if dense:
        return _fallback_dir(FA, FB, dens)
    tr = _track_dir(PA, PB, FA, FB)
    if tr is None:
        return _fallback_dir(FA, FB, dens)
    Cpred, matched = tr
    if matched is None:
        return _fallback_dir(FA, FB, dens)

    pa, pb = matched
    dx = pb[:, 0] - pa[:, 0]
    dy = pb[:, 1] - pa[:, 1]
    wb = np.clip(np.minimum(pa[:, 2], pb[:, 2]), 0.5, 4.0)
    obs = [(pa[k, 0], pa[k, 1], dx[k], dy[k], float(wb[k]))
           for k in range(len(pa)) if np.hypot(pa[k, 0] - _C, pa[k, 1] - _C) < 42.0]
    obs.extend(_patch_obs(FA, FB, PA, Cpred, dens))

    if len(obs) >= 4:
        ans = _center_fit(obs)
        if ans is not None:
            return ans
    return _fallback_dir(FA, FB, dens)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    FA = _prep(A, G)
    FB = _prep(B, G)

    PA = _detect(FA)
    PB = _detect(FB)

    na = int((np.hypot(PA[:, 0] - _C, PA[:, 1] - _C) < 43.0).sum()) if len(PA) else 0
    nb = int((np.hypot(PB[:, 0] - _C, PB[:, 1] - _C) < 43.0).sum()) if len(PB) else 0
    dens = 0.5 * (na + nb) * 100.0 / (np.pi * 43.0 * 43.0)

    if min(len(PA), len(PB)) < 5:
        a = _corr_init(FA, FB)
        b = _corr_init(FB, FA)
        return 0.5 * (a[0] - b[0]), 0.5 * (a[1] - b[1])

    dense = (max(na, nb) > 235 or len(PA) + len(PB) > 470)

    ab = _direction(PA, PB, FA, FB, dens, dense)
    ba = _direction(PB, PA, FB, FA, dens, dense)

    u = 0.5 * (ab[0] - ba[0])
    v = 0.5 * (ab[1] - ba[1])
    if not np.isfinite(u) or not np.isfinite(v):
        a = _corr_init(FA, FB)
        b = _corr_init(FB, FA)
        return 0.5 * (a[0] - b[0]), 0.5 * (a[1] - b[1])
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))
