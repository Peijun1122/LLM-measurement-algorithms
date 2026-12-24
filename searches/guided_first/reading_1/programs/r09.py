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
    return nd.gaussian_filter(R, 0.70) - nd.gaussian_filter(R, 2.80)


def _bilin(F, y, x):
    n, m = F.shape
    y = np.clip(y, 0.0, n - 1.0001)
    x = np.clip(x, 0.0, m - 1.0001)
    y0 = np.floor(y).astype(np.intp)
    x0 = np.floor(x).astype(np.intp)
    y1 = np.minimum(y0 + 1, n - 1)
    x1 = np.minimum(x0 + 1, m - 1)
    wy = y - y0
    wx = x - x0
    return ((F[y0, x0] * (1.0 - wx) + F[y0, x1] * wx) * (1.0 - wy) +
            (F[y1, x0] * (1.0 - wx) + F[y1, x1] * wx) * wy)


def _init_dir(FA, FB):
    n = FA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - _C) ** 2 + (Y - _C) ** 2) / (2.0 * 24.0 ** 2))
    a = FA * w
    b = FB * w
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    mid = n // 2
    R = 10
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = min(max(j, 1), 2 * R - 1)
    i = min(max(i, 1), 2 * R - 1)
    rr, cc = mid - R + j, mid - R + i
    u = float(cc - mid)
    v = float(rr - mid)
    if 1 <= cc < n - 1:
        u += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        v += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))


def _global_init(FA, FB):
    u1, v1 = _init_dir(FA, FB)
    u2, v2 = _init_dir(FB, FA)
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2)


def _density(FA, FB):
    cnt = 0
    for F in (FA, FB):
        med = float(np.median(F))
        sig = 1.4826 * float(np.median(np.abs(F - med))) + 1e-9
        mx = nd.maximum_filter(F, size=3, mode='nearest')
        ys, xs = np.where((F == mx) & (F > med + 2.7 * sig))
        if len(ys):
            dd = (xs - _C) ** 2 + (ys - _C) ** 2
            cnt += int((dd < 44.0 * 44.0).sum())
    return 0.5 * cnt * 100.0 / (np.pi * 44.0 * 44.0)


def _local_flow(levels, cx, cy, r, u_start, v_start):
    ys = np.arange(cy - r, cy + r + 1)
    xs = np.arange(cx - r, cx + r + 1)
    if ys[0] < 0 or xs[0] < 0 or ys[-1] >= 128 or xs[-1] >= 128:
        return None
    Yp, Xp = np.meshgrid(ys, xs, indexing='ij')
    dxn = (Xp - cx) / float(r)
    dyn = (Yp - cy) / float(r)
    rad2 = dxn * dxn + dyn * dyn
    Wsp = np.exp(-rad2 / (2.0 * 0.82 ** 2))
    Wsp[rad2 > 1.05] = 0.0
    if float(Wsp.sum()) <= 1e-12:
        return None

    # u0, ux, uy, v0, vx, vy.  Slopes are displacement at radius r.
    p = np.array([u_start, 0.0, 0.0, v_start, 0.0, 0.0], float)
    final = None

    for a, b, ay, ax, by, bx, iters in levels:
        for _ in range(iters):
            U = p[0] + p[1] * dxn + p[2] * dyn
            V = p[3] + p[4] * dxn + p[5] * dyn
            ya = Yp - 0.5 * V
            xa = Xp - 0.5 * U
            yb = Yp + 0.5 * V
            xb = Xp + 0.5 * U

            am = _bilin(a, ya, xa)
            bm = _bilin(b, yb, xb)
            gax = _bilin(ax, ya, xa)
            gay = _bilin(ay, ya, xa)
            gbx = _bilin(bx, yb, xb)
            gby = _bilin(by, yb, xb)

            gx = 0.5 * (gax + gbx)
            gy = 0.5 * (gay + gby)
            rr = bm - am

            sw = float(Wsp.sum()) + 1e-12
            sc = np.sqrt(float((Wsp * rr * rr).sum()) / sw) + 1e-9
            if sc < 1e-7:
                if float((Wsp * (gx * gx + gy * gy)).sum()) < 1e-10:
                    return None
                w = Wsp
            else:
                w = Wsp / (1.0 + (rr / (2.5 * sc)) ** 2)

            et = float((Wsp * (gx * gx + gy * gy)).sum())
            if et < 1e-10:
                return None

            J = np.stack([
                gx, gx * dxn, gx * dyn,
                gy, gy * dxn, gy * dyn
            ], axis=-1).reshape(-1, 6)
            wf = w.ravel()
            rf = rr.ravel()

            H0 = J.T @ (J * wf[:, None])
            g = J.T @ (wf * rf)
            tr = float(np.trace(H0)) + 1e-12
            regv = np.array([1e-6, 1.8e-3, 1.8e-3,
                             1e-6, 1.8e-3, 1.8e-3], float) * tr
            H = H0 + np.diag(regv + 1e-12)

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, g, rcond=None)[0]

            dp[[0, 3]] = np.clip(dp[[0, 3]], -1.2, 1.2)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.9, 0.9)
            p += dp
            p[0] = np.clip(p[0], -10.0, 10.0)
            p[3] = np.clip(p[3], -10.0, 10.0)
            p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -6.0, 6.0)
            final = (H0, am, bm, rr, w)

            if np.max(np.abs(dp)) < 5e-4:
                break

    if final is None:
        return None

    H0, am, bm, rr, _ = final
    A2 = H0[np.ix_([0, 3], [0, 3])]
    det = float(A2[0, 0] * A2[1, 1] - A2[0, 1] * A2[1, 0])
    if det <= 1e-16 or not np.isfinite(det):
        return None

    Ebase = float((Wsp * (am * am + bm * bm)).sum())
    Eres = float((Wsp * rr * rr).sum())
    if Ebase <= 1e-12:
        return None
    explained = 1.0 - Eres / (Ebase + 1e-12)
    explained = float(np.clip(explained, 0.04, 1.0))
    q = np.sqrt(det) * explained
    if not np.isfinite(q) or q <= 1e-9:
        return None

    u = float(p[0])
    v = float(p[3])
    if abs(u) > 10.5 or abs(v) > 10.5:
        return None
    return u, v, q


def _fit_center(obs, step):
    if obs is None or len(obs) == 0:
        return None
    O = np.asarray(obs, float)
    X = O[:, 0]
    Y = O[:, 1]
    D = O[:, 2:4]
    q = np.maximum(O[:, 4], 1e-9)
    r2 = X * X + Y * Y

    chosen = None
    order = 0
    for mult in (1.0, 1.35, 1.8, 2.4, 3.2, 4.5):
        s = max(4.0, mult * step)
        w0 = q * np.exp(-r2 / (2.0 * s * s))
        sw = float(w0.sum())
        if sw <= 1e-14:
            continue
        w2 = float((w0 * w0).sum()) + 1e-18
        neff = sw * sw / w2
        mx = float((w0 * X).sum() / sw)
        my = float((w0 * Y).sum() / sw)
        off = np.hypot(mx, my)
        vx = float((w0 * (X - mx) ** 2).sum() / sw)
        vy = float((w0 * (Y - my) ** 2).sum() / sw)

        if (neff >= 7.5 and vx > (0.22 * s) ** 2 and
                vy > (0.22 * s) ** 2 and off < 0.95 * s):
            chosen, order = w0, 2
            break
        if (neff >= 4.0 and vx > 0.0 and vy > 0.0 and
                off < 1.15 * s):
            chosen, order = w0, 1
            break

    if chosen is None:
        s = 5.0 * step
        chosen = q * np.exp(-r2 / (2.0 * s * s)) + 1e-9 * q
        order = 1 if len(O) >= 3 else 0

    Xn = X / 20.0
    Yn = Y / 20.0
    if order == 2:
        Phi = np.column_stack([np.ones(len(X)), Xn, Yn,
                               Xn * Xn, Yn * Yn, Xn * Yn])
        regv = np.array([1e-9, 1e-5, 1e-5,
                         0.0028, 0.0028, 0.0032], float)
    elif order == 1:
        Phi = np.column_stack([np.ones(len(X)), Xn, Yn])
        regv = np.array([1e-9, 2e-5, 2e-5], float)
    else:
        c = (chosen[:, None] * D).sum(axis=0) / (chosen.sum() + 1e-12)
        return float(c[0]), float(c[1])

    sw = float(chosen.sum()) + 1e-12
    H = Phi.T @ (Phi * chosen[:, None]) + np.diag(regv * sw + 1e-12)
    b = Phi.T @ (chosen[:, None] * D)
    try:
        C = np.linalg.solve(H, b)
    except np.linalg.LinAlgError:
        C = np.linalg.lstsq(H, b, rcond=None)[0]

    u = float(C[0, 0])
    v = float(C[0, 1])
    if order == 2:
        u += _Q * float(C[3, 0] + C[4, 0])
        v += _Q * float(C[3, 1] + C[4, 1])
    return u, v


def estimate(A, B, G):
    FA = _prep(A, G)
    FB = _prep(B, G)

    sc0 = np.sqrt(0.5 * (float(np.mean(FA * FA)) +
                         float(np.mean(FB * FB)))) + 1e-12
    FA = FA / sc0
    FB = FB / sc0

    u0, v0 = _global_init(FA, FB)

    dens = _density(FA, FB)
    if dens < 1.5:
        step, r = 12, 16
    elif dens < 4.0:
        step, r = 10, 14
    elif dens < 8.0:
        step, r = 8, 11
    else:
        step, r = 6, 9

    levels = []
    for sg, iters in ((1.30, 5), (0.60, 5), (0.0, 3)):
        if sg > 0.0:
            a = nd.gaussian_filter(FA, sg)
            b = nd.gaussian_filter(FB, sg)
        else:
            a = FA
            b = FB
        ay, ax = np.gradient(a)
        by, bx = np.gradient(b)
        levels.append((a, b, ay, ax, by, bx, iters))

    offsets = [
        (0, 0),
        (step, 0), (-step, 0), (0, step), (0, -step),
        (step, step), (step, -step), (-step, step), (-step, -step),
        (2 * step, 0), (-2 * step, 0), (0, 2 * step), (0, -2 * step)
    ]

    obs = []
    for ox, oy in offsets:
        cx = 64 + int(ox)
        cy = 64 + int(oy)
        res = _local_flow(levels, cx, cy, r, u0, v0)
        if res is None:
            continue
        uu, vv, qq = res
        obs.append((cx - _C, cy - _C, uu, vv, qq))

    ans = _fit_center(obs, step)
    if ans is None:
        return float(np.clip(u0, -10.0, 10.0)), float(np.clip(v0, -10.0, 10.0))

    u, v = ans
    if not np.isfinite(u) or not np.isfinite(v):
        return float(np.clip(u0, -10.0, 10.0)), float(np.clip(v0, -10.0, 10.0))
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))
