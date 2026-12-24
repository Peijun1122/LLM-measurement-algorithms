import numpy as np
from scipy import ndimage as nd


def _axis_off(l, c, r):
    if not (np.isfinite(l) and np.isfinite(c) and np.isfinite(r)):
        return 0.0
    ql, qc, qr = l, c, r
    if l > 1e-8 and c > 1e-8 and r > 1e-8:
        ql, qc, qr = np.log(l), np.log(c), np.log(r)
    den = ql - 2.0 * qc + qr
    if den >= -1e-10 or not np.isfinite(den):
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


def _const_fit(a, b, b_spl, cands):
    c = 63.5
    k, nc = 24, 80
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    w = np.exp(-r2 / (2.0 * 13.0 ** 2))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12
    ac = a[k:k + nc, k:k + nc]
    da = (ac - float((w * ac).sum() / sw)).ravel()
    norm_a = float(np.dot(wf, da * da)) + 1e-12

    def evaluate(u, v):
        bw = nd.map_coordinates(
            b_spl, [Y + v, X + u], order=3, mode='nearest', prefilter=False
        )
        bwf = bw.ravel()
        db = bwf - float(np.dot(wf, bwf) / sw)
        vb = float(np.dot(wf, db * db))
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db
        sc = float(np.dot(wf, da * db)) / np.sqrt(norm_a * vb + 1e-18)
        if not np.isfinite(sc):
            sc = -2.0
        return sc, bw, db

    u, v, best = 0.0, 0.0, -2.0
    for uu, vv in cands:
        s, _, _ = evaluate(uu, vv)
        if s > best:
            best, u, v = s, float(uu), float(vv)

    score, bw, db = evaluate(u, v)
    for _ in range(5):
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
        tr = hxx + hyy
        H = np.array([[hxx + 1e-8 * tr, hxy],
                      [hxy, hyy + 1e-8 * tr]])
        try:
            st = np.linalg.solve(H, np.array([rx, ry]))
        except np.linalg.LinAlgError:
            break
        du, dv = float(st[0]), float(st[1])
        if not (np.isfinite(du) and np.isfinite(dv)):
            break
        nn = np.hypot(du, dv)
        if nn > 0.7:
            du *= 0.7 / nn
            dv *= 0.7 / nn
        nu = float(np.clip(u + du, -10.0, 10.0))
        nv = float(np.clip(v + dv, -10.0, 10.0))
        ns, nbw, ndb = evaluate(nu, nv)
        if ns + 1e-8 < score:
            nu, nv = u + 0.35 * du, v + 0.35 * dv
            ns, nbw, ndb = evaluate(nu, nv)
            if ns + 1e-8 < score:
                break
        u, v = nu, nv
        score, bw, db = ns, nbw, ndb
        if abs(du) + abs(dv) < 2e-3:
            break
    return float(u), float(v)


def _affine_fit(a, b, b_spl, u0, v0):
    c = 63.5
    k, nc = 28, 72
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    w = np.exp(-r2 / (2.0 * 12.5 ** 2))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12

    xn = ((X - c) / 20.0).ravel()
    yn = ((Y - c) / 20.0).ravel()
    ac = a[k:k + nc, k:k + nc]
    da = (ac - float((w * ac).sum() / sw)).ravel()
    va = float(np.dot(wf, da * da))
    if va <= 1e-14:
        return None

    gx_img = np.gradient(b, axis=1)
    gy_img = np.gradient(b, axis=0)

    def evaluate(p):
        U = p[0] + p[1] * (X - c) / 20.0 + p[2] * (Y - c) / 20.0
        V = p[3] + p[4] * (X - c) / 20.0 + p[5] * (Y - c) / 20.0
        coords = [Y + V, X + U]
        bw = nd.map_coordinates(
            b_spl, coords, order=3, mode='nearest', prefilter=False
        )
        bx = nd.map_coordinates(
            gx_img, coords, order=1, mode='nearest', prefilter=False
        )
        by = nd.map_coordinates(
            gy_img, coords, order=1, mode='nearest', prefilter=False
        )
        bwf = bw.ravel()
        db = bwf - float(np.dot(wf, bwf) / sw)
        vb = float(np.dot(wf, db * db))
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, None
        num = float(np.dot(wf, da * db))
        score = num / np.sqrt(va * vb + 1e-18)
        if not np.isfinite(score):
            return -2.0, None
        gain = float(np.clip(num / (vb + 1e-18), 0.10, 10.0))
        return score, (bw, db, bx.ravel(), by.ravel(), gain, vb)

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    score, dat = evaluate(p)
    if dat is None:
        return None

    for _ in range(4):
        bw, db, bx, by, gain, vb = dat
        r = gain * db - da
        sc = np.sqrt(float(np.dot(wf, r * r)) / sw) + 1e-8
        wt = wf / (1.0 + (r / (2.5 * sc)) ** 2)

        jx = gain * bx
        jy = gain * by
        J = np.empty((wf.size, 6), float)
        J[:, 0] = jx
        J[:, 1] = jx * xn
        J[:, 2] = jx * yn
        J[:, 3] = jy
        J[:, 4] = jy * xn
        J[:, 5] = jy * yn
        H = J.T @ (J * wt[:, None])
        rhs = -(J.T @ (wt * r))

        base = max(0.5 * (H[0, 0] + H[3, 3]), 1e-8)
        lam = 0.015 * base
        H[0, 0] += 1e-7 * base
        H[3, 3] += 1e-7 * base
        for ii in (1, 2, 4, 5):
            H[ii, ii] += lam
        try:
            dp = np.linalg.solve(H + np.eye(6) * 1e-10, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break

        lim = np.array([0.55, 0.18, 0.18, 0.55, 0.18, 0.18], float)
        ratio = float(np.max(np.abs(dp) / lim))
        if ratio > 1.0:
            dp /= ratio

        accepted = False
        for sh in (1.0, 0.4, 0.15):
            q = p + sh * dp
            q[0] = float(np.clip(q[0], -10.0, 10.0))
            q[3] = float(np.clip(q[3], -10.0, 10.0))
            q[1] = float(np.clip(q[1], -0.85, 0.85))
            q[2] = float(np.clip(q[2], -0.85, 0.85))
            q[4] = float(np.clip(q[4], -0.85, 0.85))
            q[5] = float(np.clip(q[5], -0.85, 0.85))
            ns, nd = evaluate(q)
            if nd is not None and ns > score + 1e-6:
                p, score, dat = q, ns, nd
                accepted = True
                break
        if not accepted:
            break
        if abs(dp[0]) + abs(dp[3]) < 1.5e-3 and \
                np.max(np.abs(dp[[1, 2, 4, 5]])) < 1.5e-3:
            break

    if not np.all(np.isfinite(p)):
        return None
    return p


def _box_score(a, b_spl, p=None, const=None):
    k, nc = 52, 24
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    ac = a[k:k + nc, k:k + nc]
    da = (ac - ac.mean()).ravel()
    va = float(np.dot(da, da))
    if va <= 1e-14:
        return -2.0

    if p is None:
        U = np.full((nc, nc), const[0], float)
        V = np.full((nc, nc), const[1], float)
    else:
        c = 63.5
        xr = (X - c) / 20.0
        yr = (Y - c) / 20.0
        U = p[0] + p[1] * xr + p[2] * yr
        V = p[3] + p[4] * xr + p[5] * yr

    if np.any(np.abs(U) > 14.0) or np.any(np.abs(V) > 14.0):
        return -2.0
    bw = nd.map_coordinates(
        b_spl, [Y + V, X + U], order=3, mode='nearest', prefilter=False
    )
    db = (bw - bw.mean()).ravel()
    vb = float(np.dot(db, db))
    if vb <= 1e-14 or not np.isfinite(vb):
        return -2.0
    s = float(np.dot(da, db)) / np.sqrt(va * vb + 1e-18)
    return s if np.isfinite(s) else -2.0


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    sa = A - G
    sb = B - G
    a = nd.gaussian_filter(sa, 0.75, mode='nearest') - \
        nd.gaussian_filter(sa, 4.0, mode='nearest')
    b = nd.gaussian_filter(sb, 0.75, mode='nearest') - \
        nd.gaussian_filter(sb, 4.0, mode='nearest')

    Yf, Xf = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    r2f = (Xf - c) ** 2 + (Yf - c) ** 2
    wp = np.exp(-r2f / (2.0 * 14.0 ** 2))
    swp = float(wp.sum()) + 1e-12
    aw = wp * (a - float((wp * a).sum() / swp))
    bw0 = b - float(b.mean())
    P = np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw0)
    mag = np.abs(P)
    mm = float(mag.mean()) + 1e-15

    cands = [(0.0, 0.0)]
    for reg in (0.02, 0.15, 0.8, 25.0):
        C = np.fft.fftshift(np.fft.ifft2(P / (mag + reg * mm)).real)
        uu, vv = _peak(C, 10)
        cands.append((float(np.clip(uu, -9.5, 9.5)),
                      float(np.clip(vv, -9.5, 9.5))))

    b_spl = nd.spline_filter(b, order=3, mode='nearest')
    ug, vg = _const_fit(a, b, b_spl, cands)
    if not (np.isfinite(ug) and np.isfinite(vg)):
        return 0.0, 0.0

    p = _affine_fit(a, b, b_spl, ug, vg)
    if p is None:
        return float(ug), float(vg)

    uc, vc = float(p[0]), float(p[3])
    if not (np.isfinite(uc) and np.isfinite(vc)):
        return float(ug), float(vg)
    if abs(uc - ug) > 3.5 or abs(vc - vg) > 3.5:
        return float(ug), float(vg)

    s_const = _box_score(a, b_spl, const=(ug, vg))
    s_aff = _box_score(a, b_spl, p=p)
    if (not np.isfinite(s_aff)) or s_aff < s_const + 0.012:
        return float(ug), float(vg)

    return float(np.clip(uc, -10.0, 10.0)), float(np.clip(vc, -10.0, 10.0))
