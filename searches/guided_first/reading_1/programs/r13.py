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
    return nd.gaussian_filter(R, 0.72) - nd.gaussian_filter(R, 2.90)


def _detect(F):
    n = F.shape[0]
    med = float(np.median(F))
    sig = 1.4826 * float(np.median(np.abs(F - med))) + 1e-9
    mx = nd.maximum_filter(F, size=3, mode='nearest')
    ys, xs = np.where((F == mx) & (F > med + 2.60 * sig))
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


def _density(PA, PB):
    cnt = 0.0
    R = 43.0
    for P in (PA, PB):
        if len(P):
            cnt += float((np.hypot(P[:, 0] - _C, P[:, 1] - _C) < R).sum())
    cnt *= 0.5
    return float(cnt * 100.0 / (np.pi * R * R))


def _corr_init(FA, FB, sigma):
    n = FA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - _C) ** 2 + (Y - _C) ** 2) /
               (2.0 * sigma * sigma))
    a = (FA - float(FA.mean())) * w
    b = (FB - float(FB.mean())) * w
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


def _local_estimate(x, y, dx, dy, base, pre=None):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    dx = np.asarray(dx, float)
    dy = np.asarray(dy, float)
    m = len(x)
    if m == 0:
        return None
    base = np.maximum(np.asarray(base, float), 1e-6)
    if pre is not None:
        base = base * np.maximum(np.asarray(pre, float), 1e-4)
    r2 = x * x + y * y
    D = np.column_stack([dx, dy])

    chosen_w = None
    order = 0
    for s in (6.0, 8.0, 10.0, 13.0, 17.0, 22.0, 28.0, 36.0):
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

        if (neff >= 12.0 and vx > (0.16 * s) ** 2 and
                vy > (0.16 * s) ** 2 and offn < 0.85):
            chosen_w, order = w, 2
            break
        if (order == 0 and neff >= 5.0 and
                vx > (0.10 * s) ** 2 and vy > (0.10 * s) ** 2 and
                offn < 1.05):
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
                         0.0040, 0.0040, 0.0045], float)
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
        sc = max(0.065, 1.4826 * float(np.median(rn)))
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


def _fit_affine(ax, ay, dx, dy, base):
    m = len(ax)
    if m == 0:
        return None
    X = (ax - _C) / 20.0
    Y = (ay - _C) / 20.0
    Phi = np.column_stack([np.ones(m), X, Y])
    D = np.column_stack([dx, dy])
    r2 = (ax - _C) ** 2 + (ay - _C) ** 2
    wsp = np.asarray(base, float) * np.exp(-r2 / (2.0 * 26.0 ** 2))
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
    return rows[ok], cols[ok]


def _track_dir(PA, PB, FA, FB, u0, v0):
    if len(PA) < 4 or len(PB) < 4:
        return None
    ra = np.hypot(PA[:, 0] - _C, PA[:, 1] - _C)
    rb = np.hypot(PB[:, 0] - _C, PB[:, 1] - _C)
    A = PA[ra < 43.0]
    B = PB[rb < 54.0]
    if len(A) < 4 or len(B) < 4:
        return None

    C = np.zeros((3, 2), float)
    C[0, 0], C[0, 1] = u0, v0
    matched = None

    for rad, maxd in ((18.0, 6.8), (31.0, 4.3), (43.0, 2.8)):
        rr = np.hypot(A[:, 0] - _C, A[:, 1] - _C)
        Ap = A[rr <= rad]
        if len(Ap) < 3:
            continue
        Xn = (Ap[:, 0] - _C) / 20.0
        Yn = (Ap[:, 1] - _C) / 20.0
        pred = np.column_stack([
            C[0, 0] + C[1, 0] * Xn + C[2, 0] * Yn,
            C[0, 1] + C[1, 1] * Xn + C[2, 1] * Yn
        ])
        mt = _match(Ap, B, pred, maxd)
        if mt is None:
            continue
        rows, cols = mt
        pa, pb = Ap[rows], B[cols]
        dx = pb[:, 0] - pa[:, 0]
        dy = pb[:, 1] - pa[:, 1]
        wb = np.clip(np.minimum(pa[:, 2], pb[:, 2]), 0.5, 4.0)
        Cn = _fit_affine(pa[:, 0], pa[:, 1], dx, dy, wb)
        if Cn is None:
            continue
        C = Cn
        matched = (pa, pb)
    if matched is None:
        return None

    pa, pb = matched
    dx = pb[:, 0] - pa[:, 0]
    dy = pb[:, 1] - pa[:, 1]
    x = pa[:, 0] - _C
    y = pa[:, 1] - _C
    Xn = x / 20.0
    Yn = y / 20.0
    px = C[0, 0] + C[1, 0] * Xn + C[2, 0] * Yn
    py = C[0, 1] + C[1, 1] * Xn + C[2, 1] * Yn
    res = np.hypot(dx - px, dy - py)
    pre = 1.0 / (1.0 + (res / 3.5) ** 2)
    base = np.clip(np.minimum(pa[:, 2], pb[:, 2]), 0.5, 4.0)
    return _local_estimate(x, y, dx, dy, base, pre)


def _sparse_dir(PA, PB, FA, FB, sigma, u0, v0):
    return _track_dir(PA, PB, FA, FB, u0, v0)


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
    den = np.sqrt(tn2 * np.maximum(varB, 1e-12)) + 1e-12
    N = corr / den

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

    N2 = N.copy()
    j0, j1 = max(0, j - 2), min(m, j + 3)
    i0, i1 = max(0, i - 2), min(m, i + 3)
    N2[j0:j1, i0:i1] = -1e9
    second = float(np.max(N2))
    uniq = max(0.16, 1.0 - max(second, 0.0) / max(c0, 1e-6))

    sx = _p3(N[j, i - 1], N[j, i], N[j, i + 1])
    sy = _p3(N[j - 1, i], N[j, i], N[j + 1, i])
    u = float(i - R) + sx
    v = float(j - R) + sy
    if abs(u) > 9.2 or abs(v) > 9.2:
        return None
    q = max(c0, 0.04) * min(1.0, snr / 3.5) * uniq
    return u, v, float(max(q, 0.01))


def _grid_dir(FA, FB, w, offsets):
    obs = []
    for oy in offsets:
        for ox in offsets:
            cy = 64 + int(oy)
            cx = 64 + int(ox)
            res = _ncc_shift(FA, FB, cy, cx, w)
            if res is None:
                continue
            u, v, q = res
            obs.append((float(cx) - _C, float(cy) - _C, u, v, q))
    return obs


def _fit_obs(obs):
    if len(obs) < 3:
        return None
    O = np.asarray(obs, float)
    return _local_estimate(O[:, 0], O[:, 1], O[:, 2], O[:, 3], O[:, 4])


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
    r1 = _fit_obs(ab) if len(ab) >= 4 else None
    r2 = _fit_obs(ba) if len(ba) >= 4 else None
    if r1 is not None and r2 is not None:
        return 0.5 * (r1[0] - r2[0]), 0.5 * (r1[1] - r2[1])

    w2 = max(w, 21)
    off2 = (-20, -10, 0, 10, 20)
    ab2 = _grid_dir(FA, FB, w2, off2)
    ba2 = _grid_dir(FB, FA, w2, off2)
    r1 = _fit_obs(ab2) if len(ab2) >= 4 else None
    r2 = _fit_obs(ba2) if len(ba2) >= 4 else None
    if r1 is not None and r2 is not None:
        return 0.5 * (r1[0] - r2[0]), 0.5 * (r1[1] - r2[1])
    return None


def _global_sym(FA, FB, sigma):
    a = _corr_init(FA, FB, sigma)
    b = _corr_init(FB, FA, sigma)
    return 0.5 * (a[0] - b[0]), 0.5 * (a[1] - b[1])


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
    dens = _density(PA, PB)

    dense = (na > 225 or nb > 225 or len(PA) + len(PB) > 440)
    if dense or min(len(PA), len(PB)) < 5:
        ans = _grid_est(FA, FB, dens)
        if ans is None:
            sig = float(np.clip(24.0 / np.sqrt(max(dens, 0.8)), 15.0, 27.0))
            ans = _global_sym(FA, FB, sig)
    else:
        sig = float(np.clip(24.0 / np.sqrt(max(dens, 0.8)), 15.0, 27.0))
        u0a, v0a = _corr_init(FA, FB, sig)
        u0b, v0b = _corr_init(FB, FA, sig)
        ab = _sparse_dir(PA, PB, FA, FB, sig, u0a, v0a)
        ba = _sparse_dir(PB, PA, FB, FA, sig, u0b, v0b)
        if ab is not None and ba is not None:
            ans = (0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1]))
        else:
            ans = _grid_est(FA, FB, dens)
            if ans is None:
                ans = _global_sym(FA, FB, sig)

    u, v = ans
    if not np.isfinite(u) or not np.isfinite(v):
        u, v = _global_sym(FA, FB, 21.0)
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))
