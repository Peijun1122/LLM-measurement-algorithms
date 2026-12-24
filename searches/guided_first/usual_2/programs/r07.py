import numpy as np
from scipy import ndimage as nd
from scipy import signal


def _axis_off(l, c, r):
    if not (np.isfinite(l) and np.isfinite(c) and np.isfinite(r)):
        return 0.0
    ql, qc, qr = l, c, r
    if l > 1e-6 and c > 1e-6 and r > 1e-6:
        ql, qc, qr = np.log(l), np.log(c), np.log(r)
        den = ql - 2.0 * qc + qr
        if den < -1e-9:
            o = 0.5 * (ql - qr) / den
            if np.isfinite(o):
                return float(np.clip(o, -0.6, 0.6))
    den = ql - 2.0 * qc + qr
    if den >= -1e-9 or not np.isfinite(den):
        return 0.0
    o = 0.5 * (ql - qr) / den
    if not np.isfinite(o):
        return 0.0
    return float(np.clip(o, -0.6, 0.6))


def _peak(C, R=10):
    n = C.shape[0]
    z = n // 2
    S = C[z - R:z + R + 1, z - R:z + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    ox = _axis_off(S[j, i - 1], S[j, i], S[j, i + 1])
    oy = _axis_off(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(i - R + ox), float(j - R + oy)


def _patches(A, B, centers, wlen, R, base_u, base_v):
    h = wlen // 2
    su = int(np.floor(base_u + 0.5))
    sv = int(np.floor(base_v + 0.5))
    out = []
    n = A.shape[0]
    for py, px in centers:
        if (py - h < 0 or py + h + 1 > n or
                px - h < 0 or px + h + 1 > n):
            continue
        qy = py + sv
        qx = px + su
        rr = h + R
        if (qy - rr < 0 or qy + rr + 1 > B.shape[0] or
                qx - rr < 0 or qx + rr + 1 > B.shape[1]):
            continue
        P = A[py - h:py + h + 1, px - h:px + h + 1]
        P0 = P - P.mean()
        va = float(np.sum(P0 * P0))
        if va <= 1e-12 or not np.isfinite(va):
            continue
        Q = B[qy - rr:qy + rr + 1, qx - rr:qx + rr + 1]
        num = signal.correlate2d(Q, P0, mode='valid')

        c1 = np.zeros((Q.shape[0] + 1, Q.shape[1] + 1), float)
        c2 = np.zeros_like(c1)
        c1[1:, 1:] = Q.cumsum(0).cumsum(1)
        QQ = Q * Q
        c2[1:, 1:] = QQ.cumsum(0).cumsum(1)
        s1 = c1[wlen:, wlen:] - c1[:-wlen, wlen:] - c1[wlen:, :-wlen] + c1[:-wlen, :-wlen]
        s2 = c2[wlen:, wlen:] - c2[:-wlen, wlen:] - c2[wlen:, :-wlen] + c2[:-wlen, :-wlen]
        vb = s2 - s1 * s1 / float(wlen * wlen)
        vb = np.maximum(vb, 1e-12)
        S = num / np.sqrt(va * vb + 1e-18)

        j, i = np.unravel_index(np.argmax(S), S.shape)
        j = int(j)
        i = int(i)
        if j <= 0 or j >= 2 * R or i <= 0 or i >= 2 * R:
            continue
        pk = float(S[j, i])
        if not np.isfinite(pk) or pk < 0.10:
            continue

        ox = _axis_off(S[j, i - 1], S[j, i], S[j, i + 1])
        oy = _axis_off(S[j - 1, i], S[j, i], S[j + 1, i])
        dx = base_u if False else float(su + (i - R) + ox)
        dy = float(sv + (j - R) + oy)

        T = S.copy()
        y0 = max(j - 1, 0)
        y1 = min(j + 2, S.shape[0])
        x0 = max(i - 1, 0)
        x1 = min(i + 2, S.shape[1])
        T[y0:y1, x0:x1] = -1e9
        sec = float(np.max(T))
        margin = max(pk - max(sec, 0.0), 0.0)
        qfac = np.clip(margin / 0.16, 0.12, 1.0)
        qual = (max(pk, 0.0) ** 2) * qfac
        if qual > 1e-5:
            out.append((float(px), float(py), dx, dy, qual))
    if len(out) == 0:
        return np.zeros((0, 5), float)
    return np.asarray(out, float)


def _fit_poly(xs, ys, us, vs, ws, target=(63.5, 63.5),
              center=(64.0, 64.0), scale=20.0, order=2):
    N = len(xs)
    if N == 0:
        return None
    if order >= 2 and N < 10:
        order = 1
    if order >= 1 and N < 4:
        order = 0

    x = (xs - center[0]) / scale
    y = (ys - center[1]) / scale
    if order == 0:
        D = np.ones((N, 1))
    elif order == 1:
        D = np.column_stack([np.ones(N), x, y])
    else:
        D = np.column_stack([np.ones(N), x, y, x * x, x * y, y * y])

    Y = np.column_stack([us, vs])
    base_w = np.maximum(ws, 1e-6).astype(float)
    w = base_w.copy()
    p = D.shape[1]
    coef = np.zeros((p, 2), float)

    for _ in range(5):
        sw = float(w.sum()) + 1e-12
        H = D.T @ (D * w[:, None])
        if p == 1:
            ridge = np.array([1e-8]) * sw
        elif p == 3:
            ridge = np.array([1e-8, 2e-5, 2e-5]) * sw
        else:
            ridge = np.array([1e-8, 3e-5, 3e-5, 3.0e-2, 3.0e-2, 3.0e-2]) * sw
        H = H + np.diag(ridge) + np.eye(p) * 1e-12
        rhs = D.T @ (w[:, None] * Y)
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coef = np.zeros((p, 2), float)
            coef[0, :] = (w[:, None] * Y).sum(axis=0) / sw
            break
        if not np.all(np.isfinite(coef)):
            return None
        pred = D @ coef
        rn = np.sqrt(np.sum((pred - Y) ** 2, axis=1))
        s = max(1.4826 * float(np.median(rn)), 0.16)
        rob = 1.0 / (1.0 + (rn / (3.0 * s)) ** 2)
        w = base_w * rob

    xt = (target[0] - center[0]) / scale
    yt = (target[1] - center[1]) / scale
    if order == 0:
        row = np.array([1.0])
    elif order == 1:
        row = np.array([1.0, xt, yt])
    else:
        row = np.array([1.0, xt, yt, xt * xt, xt * yt, yt * yt])
    val = row @ coef
    if not (np.isfinite(val[0]) and np.isfinite(val[1])):
        return None
    return float(val[0]), float(val[1]), coef, order


def _eval_poly(coef, order, X, Y, center=(64.0, 64.0), scale=20.0):
    x = (X - center[0]) / scale
    y = (Y - center[1]) / scale
    if order == 0:
        u = coef[0, 0] + 0.0 * x
        v = coef[0, 1] + 0.0 * y
    elif order == 1:
        u = coef[0, 0] + coef[1, 0] * x + coef[2, 0] * y
        v = coef[0, 1] + coef[1, 1] * x + coef[2, 1] * y
    else:
        u = (coef[0, 0] + coef[1, 0] * x + coef[2, 0] * y +
             coef[3, 0] * x * x + coef[4, 0] * x * y + coef[5, 0] * y * y)
        v = (coef[0, 1] + coef[1, 1] * x + coef[2, 1] * y +
             coef[3, 1] * x * x + coef[4, 1] * x * y + coef[5, 1] * y * y)
    return u, v


def _gn_field(a, b_spl, k, nc, Ufield, Vfield, sigma):
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    w = np.exp(-r2 / (2.0 * sigma * sigma))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12
    af = a[k:k + nc, k:k + nc].ravel()
    da = af - float(np.dot(wf, af) / sw)
    normA = float(np.dot(wf, da * da))
    if normA <= 1e-14:
        return 0.0, 0.0, -1.0

    def evaluate(du, dv):
        bw = nd.map_coordinates(
            b_spl, [Y + Vfield + dv, X + Ufield + du],
            order=3, mode='nearest', prefilter=False
        )
        bwf = bw.ravel()
        db = bwf - float(np.dot(wf, bwf) / sw)
        vb = float(np.dot(wf, db * db))
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db
        s = float(np.dot(wf, da * db)) / np.sqrt(normA * vb + 1e-18)
        return s, bw, db

    du = 0.0
    dv = 0.0
    score, bw, db = evaluate(du, dv)
    best_s, best_u, best_v = score, 0.0, 0.0

    for _ in range(4):
        gy, gx = np.gradient(bw)
        gx = gx.ravel()
        gy = gy.ravel()
        r = db - da
        sc = np.sqrt(float(np.dot(wf, r * r)) / sw) + 1e-8
        wt = wf / (1.0 + (r / (2.5 * sc)) ** 2)
        hxx = float(np.dot(wt, gx * gx)) + 1e-10
        hxy = float(np.dot(wt, gx * gy))
        hyy = float(np.dot(wt, gy * gy)) + 1e-10
        rx = -float(np.dot(wt, gx * r))
        ry = -float(np.dot(wt, gy * r))
        H = np.array([[hxx + 1e-7 * (hxx + hyy), hxy],
                      [hxy, hyy + 1e-7 * (hxx + hyy)]])
        try:
            step = np.linalg.solve(H, np.array([rx, ry]))
        except np.linalg.LinAlgError:
            break
        du_s, dv_s = float(step[0]), float(step[1])
        if not (np.isfinite(du_s) and np.isfinite(dv_s)):
            break
        st = np.hypot(du_s, dv_s)
        if st > 0.45:
            du_s *= 0.45 / st
            dv_s *= 0.45 / st

        ns, nbw, ndb = evaluate(du + du_s, dv + dv_s)
        if ns + 1e-7 < score:
            du_s *= 0.4
            dv_s *= 0.4
            ns, nbw, ndb = evaluate(du + du_s, dv + dv_s)
            if ns + 1e-7 < score:
                break
        du += du_s
        dv += dv_s
        score, bw, db = ns, nbw, ndb
        if score > best_s:
            best_s, best_u, best_v = score, du, dv
        if abs(du_s) + abs(dv_s) < 2e-3:
            break
    return float(best_u), float(best_v), float(best_s)


def _score_const(a, b_spl, k, nc, u, v, sigma):
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    w = np.exp(-r2 / (2.0 * sigma * sigma))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12
    af = a[k:k + nc, k:k + nc].ravel()
    da = af - float(np.dot(wf, af) / sw)
    va = float(np.dot(wf, da * da))
    if va <= 1e-14:
        return -1.0
    bw = nd.map_coordinates(
        b_spl, [Y + v, X + u], order=1, mode='nearest', prefilter=False
    ).ravel()
    db = bw - float(np.dot(wf, bw) / sw)
    vb = float(np.dot(wf, db * db))
    if vb <= 1e-14 or not np.isfinite(vb):
        return -1.0
    return float(np.dot(wf, da * db)) / np.sqrt(va * vb + 1e-18)


def _initial_shift(a, b):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    wp = np.exp(-r2 / (2.0 * 16.0 ** 2))
    sw = float(wp.sum()) + 1e-12
    aw = wp * (a - float((wp * a).sum() / sw))
    bw = wp * (b - float((wp * b).sum() / sw))
    P = np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)
    mag = np.abs(P)
    mm = float(mag.mean()) + 1e-15

    cand = [(0.0, 0.0)]
    for reg in (0.02, 0.15, 0.8, 25.0):
        C = np.fft.fftshift(np.fft.ifft2(P / (mag + reg * mm)).real)
        u, v = _peak(C, 10)
        cand.append((float(np.clip(u, -9.5, 9.5)),
                     float(np.clip(v, -9.5, 9.5))))

    k = 44
    nc = 40
    Yc, Xc = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2c = (Xc - 63.5) ** 2 + (Yc - 63.5) ** 2
    wc = np.exp(-r2c / (2.0 * 11.0 ** 2))
    wcf = wc.ravel()
    swc = float(wcf.sum()) + 1e-12
    af = a[k:k + nc, k:k + nc].ravel()
    da = af - float(np.dot(wcf, af) / swc)
    va = float(np.dot(wcf, da * da)) + 1e-12

    best_s = -2.0
    best = (0.0, 0.0)
    for u, v in cand:
        bwf = nd.map_coordinates(
            b, [Yc + v, Xc + u], order=1, mode='nearest'
        ).ravel()
        db = bwf - float(np.dot(wcf, bwf) / swc)
        vb = float(np.dot(wcf, db * db))
        if vb <= 1e-14:
            s = -1.0
        else:
            s = float(np.dot(wcf, da * db)) / np.sqrt(va * vb + 1e-18)
        if np.isfinite(s) and s > best_s:
            best_s = s
            best = (u, v)
    return float(best[0]), float(best[1])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    sa = A - G
    sb = B - G
    a = nd.gaussian_filter(sa, 0.75) - nd.gaussian_filter(sa, 4.0)
    b = nd.gaussian_filter(sb, 0.75) - nd.gaussian_filter(sb, 4.0)

    u0, v0 = _initial_shift(a, b)
    b_spl = nd.spline_filter(b, order=3, mode='nearest')

    vals = (44, 54, 64, 74, 84)
    centers = [(y, x) for y in vals for x in vals]
    dat = _patches(a, b, centers, 27, 6, u0, v0)

    def fallback():
        U = np.full((56, 56), u0, float)
        V = np.full((56, 56), v0, float)
        du, dv, _ = _gn_field(a, b_spl, 36, 56, U, V, 11.0)
        return (float(np.clip(u0 + du, -10.0, 10.0)),
                float(np.clip(v0 + dv, -10.0, 10.0)))

    if len(dat) < 5:
        return fallback()

    xs = dat[:, 0]
    ys = dat[:, 1]
    ws = dat[:, 4] * np.exp(-((xs - 64.0) ** 2 + (ys - 64.0) ** 2) /
                            (2.0 * 23.0 ** 2))
    fit1 = _fit_poly(xs, ys, dat[:, 2], dat[:, 3], ws, order=2)
    if fit1 is None:
        return fallback()
    _, _, coef1, ord1 = fit1

    k0 = 24
    nc0 = 80
    Yc, Xc = np.mgrid[k0:k0 + nc0, k0:k0 + nc0].astype(float)
    U1, V1 = _eval_poly(coef1, ord1, Xc, Yc)
    U1 = np.clip(U1, -11.0, 11.0)
    V1 = np.clip(V1, -11.0, 11.0)
    bw_crop = nd.map_coordinates(
        b_spl, [Yc + V1, Xc + U1],
        order=3, mode='nearest', prefilter=False
    )
    acrop = a[k0:k0 + nc0, k0:k0 + nc0]

    lv = (20, 30, 40, 50, 60)
    lcent = [(y, x) for y in lv for x in lv]
    dat2 = _patches(acrop, bw_crop, lcent, 27, 4, 0.0, 0.0)

    if len(dat2) >= 5:
        gx2 = dat2[:, 0] + k0
        gy2 = dat2[:, 1] + k0
        Uf1, Vf1 = _eval_poly(coef1, ord1, gx2, gy2)
        tu = Uf1 + dat2[:, 2]
        tv = Vf1 + dat2[:, 3]
        ws2 = dat2[:, 4] * np.exp(-((gx2 - 63.5) ** 2 + (gy2 - 63.5) ** 2) /
                                  (2.0 * 18.0 ** 2))
        fit2 = _fit_poly(gx2, gy2, tu, tv, ws2, order=2)
    else:
        fit2 = None

    if fit2 is not None and np.isfinite(fit2[0]) and np.isfinite(fit2[1]):
        uc, vc, coef2, ord2 = fit2
    else:
        Uf, Vf = _eval_poly(coef1, ord1, np.array(63.5), np.array(63.5))
        uc, vc = float(Uf), float(Vf)
        coef2, ord2 = coef1, ord1

    if not (np.isfinite(uc) and np.isfinite(vc)) or abs(uc) > 11 or abs(vc) > 11:
        return fallback()

    k1 = 36
    nc1 = 56
    Yn, Xn = np.mgrid[k1:k1 + nc1, k1:k1 + nc1].astype(float)
    Uf, Vf = _eval_poly(coef2, ord2, Xn, Yn)
    Uf = np.clip(Uf, -11.0, 11.0)
    Vf = np.clip(Vf, -11.0, 11.0)
    du, dv, _ = _gn_field(a, b_spl, k1, nc1, Uf, Vf, 10.5)
    uf = uc + du
    vf = vc + dv

    if not (np.isfinite(uf) and np.isfinite(vf)) or abs(uf) > 12 or abs(vf) > 12:
        return fallback()

    sf = _score_const(a, b_spl, 50, 28, uf, vf, 8.5)
    sg = _score_const(a, b_spl, 50, 28, u0, v0, 8.5)
    if (not np.isfinite(sf)) or (sf < sg - 0.08):
        return fallback()

    return float(np.clip(uf, -10.0, 10.0)), float(np.clip(vf, -10.0, 10.0))
