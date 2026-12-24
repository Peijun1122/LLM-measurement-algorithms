import numpy as np
from scipy import ndimage as nd


def _axis_off(l, c, r):
    if not (np.isfinite(l) and np.isfinite(c) and np.isfinite(r)):
        return 0.0
    if l > 1e-8 and c > 1e-8 and r > 1e-8:
        ql, qc, qr = np.log(l), np.log(c), np.log(r)
    else:
        ql, qc, qr = l, c, r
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


def _phase_candidates(a, b):
    n = a.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    wp = np.exp(-r2 / (2.0 * 13.0 ** 2))
    sw = float(wp.sum()) + 1e-12
    aw = wp * (a - float((wp * a).sum() / sw))
    P = np.conj(np.fft.fft2(aw)) * np.fft.fft2(b - float(b.mean()))
    mag = np.abs(P)
    mm = float(mag.mean()) + 1e-15
    cands = [(0.0, 0.0)]
    for reg in (0.02, 0.15, 0.8, 25.0):
        C = np.fft.fftshift(np.fft.ifft2(P / (mag + reg * mm)).real)
        u, v = _peak(C, 10)
        cands.append((float(np.clip(u, -9.5, 9.5)),
                      float(np.clip(v, -9.5, 9.5))))
    return cands


def _central_phase(a, b, n=48):
    k = (128 - n) // 2
    x = a[k:k + n, k:k + n]
    y = b[k:k + n, k:k + n]
    h = np.outer(np.hanning(n), np.hanning(n))
    xa = (x - float(x.mean())) * h
    yb = (y - float(y.mean())) * h
    F = np.conj(np.fft.fft2(xa)) * np.fft.fft2(yb)
    C = np.fft.fftshift(np.fft.ifft2(F / (np.abs(F) + 1e-9)).real)
    j, i = np.unravel_index(C.argmax(), C.shape)
    j0, i0 = max(j - 1, 0), max(i - 1, 0)
    P = np.maximum(C[j0:j0 + 3, i0:i0 + 3], 0.0)
    yy, xx = np.mgrid[j0:j0 + P.shape[0], i0:i0 + P.shape[1]]
    s = float(P.sum()) + 1e-12
    u = float((P * xx).sum() / s - n // 2)
    v = float((P * yy).sum() / s - n // 2)
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))


def _fit_const(a, b_spl, starts, sigma, iters=6, order=3):
    c = 63.5
    R = int(np.clip(np.ceil(3.0 * sigma), 16, 39))
    k, ke = 64 - R, 64 + R
    Y, X = np.mgrid[k:ke, k:ke].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    w = np.exp(-r2 / (2.0 * sigma * sigma))
    sw = float(w.sum()) + 1e-12
    ac = a[k:ke, k:ke]
    da = ac - float((w * ac).sum() / sw)
    va = float((w * da * da).sum())
    if va <= 1e-14:
        return 0.0, 0.0, -2.0

    def evaluate(u, v):
        bw = nd.map_coordinates(
            b_spl, [Y + v, X + u],
            order=order, mode='nearest', prefilter=False
        )
        db = bw - float((w * bw).sum() / sw)
        vb = float((w * db * db).sum())
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db
        sc = float((w * da * db).sum()) / np.sqrt(va * vb + 1e-18)
        if not np.isfinite(sc):
            sc = -2.0
        return sc, bw, db

    u, v, score = 0.0, 0.0, -2.0
    for uu, vv in starts:
        sc, _, _ = evaluate(float(uu), float(vv))
        if np.isfinite(sc) and sc > score:
            u, v, score = float(uu), float(vv), float(sc)

    score, bw, db = evaluate(u, v)
    for _ in range(iters):
        if not np.isfinite(score) or score <= -1.8:
            break
        gy, gx = np.gradient(bw)
        r = db - da
        scn = np.sqrt(float((w * r * r).sum()) / sw) + 1e-8
        wt = (w / (1.0 + (r / (2.5 * scn)) ** 2)).ravel()
        gx = gx.ravel()
        gy = gy.ravel()
        rf = r.ravel()
        hxx = float(np.dot(wt, gx * gx)) + 1e-10
        hxy = float(np.dot(wt, gx * gy))
        hyy = float(np.dot(wt, gy * gy)) + 1e-10
        rx = -float(np.dot(wt, gx * rf))
        ry = -float(np.dot(wt, gy * rf))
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
        if nn > 0.65:
            du *= 0.65 / nn
            dv *= 0.65 / nn

        accepted = False
        for sh in (1.0, 0.45, 0.18):
            nu = float(np.clip(u + sh * du, -9.5, 9.5))
            nv = float(np.clip(v + sh * dv, -9.5, 9.5))
            ns, nbw, ndb = evaluate(nu, nv)
            if np.isfinite(ns) and ns + 1e-9 >= score:
                u, v, score, bw, db = nu, nv, ns, nbw, ndb
                accepted = True
                break
        if not accepted:
            break
        if abs(du) + abs(dv) < 1.5e-3:
            break

    return float(u), float(v), float(score)


def _fit_affine(a, b_spl, u0, v0, sigma=10.0, iters=5):
    c = 63.5
    R = int(np.clip(np.ceil(3.0 * sigma), 18, 34))
    k, ke = 64 - R, 64 + R
    Y, X = np.mgrid[k:ke, k:ke].astype(float)
    x = (X - c) / 10.0
    y = (Y - c) / 10.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    w = np.exp(-r2 / (2.0 * sigma * sigma))
    sw = float(w.sum()) + 1e-12
    ac = a[k:ke, k:ke]
    da = ac - float((w * ac).sum() / sw)
    va = float((w * da * da).sum())
    if va <= 1e-14:
        return None, -2.0

    p = np.array([float(u0), 0.0, 0.0, float(v0), 0.0, 0.0], float)

    def evaluate(pp):
        uf = pp[0] + pp[1] * x + pp[2] * y
        vf = pp[3] + pp[4] * x + pp[5] * y
        bw = nd.map_coordinates(
            b_spl, [Y + vf, X + uf],
            order=3, mode='nearest', prefilter=False
        )
        db = bw - float((w * bw).sum() / sw)
        vb = float((w * db * db).sum())
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db
        sc = float((w * da * db).sum()) / np.sqrt(va * vb + 1e-18)
        if not np.isfinite(sc):
            sc = -2.0
        return sc, bw, db

    score, bw, db = evaluate(p)
    if not np.isfinite(score) or score <= -1.8:
        return None, float(score)

    for _ in range(iters):
        gy, gx = np.gradient(bw)
        r = db - da
        scn = np.sqrt(float((w * r * r).sum()) / sw) + 1e-8
        wt = (w / (1.0 + (r / (2.5 * scn)) ** 2)).ravel()
        gx = gx.ravel()
        gy = gy.ravel()
        xf = x.ravel()
        yf = y.ravel()
        rf = r.ravel()
        J = np.stack([gx, gx * xf, gx * yf,
                      gy, gy * xf, gy * yf], axis=1)
        H = J.T @ (J * wt[:, None])
        rhs = -(J.T @ (wt * rf))
        tr = float(H[0, 0] + H[3, 3]) + 1e-10
        lam = 0.22 * tr
        for ii in (1, 2, 4, 5):
            H[ii, ii] += lam
        H[0, 0] += 1e-7 * tr
        H[3, 3] += 1e-7 * tr
        try:
            dp = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break
        dp[0] = float(np.clip(dp[0], -0.40, 0.40))
        dp[3] = float(np.clip(dp[3], -0.40, 0.40))
        for ii in (1, 2, 4, 5):
            dp[ii] = float(np.clip(dp[ii], -0.60, 0.60))

        accepted = False
        for sh in (1.0, 0.45, 0.18):
            np_ = p + sh * dp
            np_[0] = float(np.clip(np_[0], -9.5, 9.5))
            np_[3] = float(np.clip(np_[3], -9.5, 9.5))
            ns, nbw, ndb = evaluate(np_)
            if np.isfinite(ns) and ns + 1e-9 >= score:
                p, score, bw, db = np_, ns, nbw, ndb
                accepted = True
                break
        if not accepted:
            break
        if abs(dp[0]) + abs(dp[3]) < 1.5e-3:
            break

    return p, float(score)


def _raw_central_refine(raw_a, raw_b_spl, u, v, iters=3):
    k, nc = 52, 24
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    ac = raw_a[k:k + nc, k:k + nc]
    da = ac - float(ac.mean())
    va = float(np.dot(da.ravel(), da.ravel()))
    if va <= 1e-14:
        return float(u), float(v), -2.0

    def evaluate(uu, vv):
        bw = nd.map_coordinates(
            raw_b_spl, [Y + vv, X + uu],
            order=5, mode='nearest', prefilter=False
        )
        db = bw - float(bw.mean())
        vb = float(np.dot(db.ravel(), db.ravel()))
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db
        sc = float(np.dot(da.ravel(), db.ravel())) / np.sqrt(va * vb + 1e-18)
        if not np.isfinite(sc):
            sc = -2.0
        return sc, bw, db

    score, bw, db = evaluate(u, v)
    if not np.isfinite(score) or score <= -1.8:
        return float(u), float(v), float(score)

    for _ in range(iters):
        gy, gx = np.gradient(bw)
        r = db - da
        scn = np.sqrt(float(np.mean(r * r))) + 1e-8
        wt = (1.0 / (1.0 + (r / (2.5 * scn)) ** 2)).ravel()
        gx = gx.ravel()
        gy = gy.ravel()
        rf = r.ravel()
        hxx = float(np.dot(wt, gx * gx)) + 1e-10
        hxy = float(np.dot(wt, gx * gy))
        hyy = float(np.dot(wt, gy * gy)) + 1e-10
        rx = -float(np.dot(wt, gx * rf))
        ry = -float(np.dot(wt, gy * rf))
        tr = hxx + hyy
        H = np.array([[hxx + 1e-7 * tr, hxy],
                      [hxy, hyy + 1e-7 * tr]])
        try:
            st = np.linalg.solve(H, np.array([rx, ry]))
        except np.linalg.LinAlgError:
            break
        du, dv = float(st[0]), float(st[1])
        if not (np.isfinite(du) and np.isfinite(dv)):
            break
        nn = np.hypot(du, dv)
        if nn > 0.16:
            du *= 0.16 / nn
            dv *= 0.16 / nn

        accepted = False
        for sh in (1.0, 0.4):
            nu = float(np.clip(u + sh * du, -9.5, 9.5))
            nv = float(np.clip(v + sh * dv, -9.5, 9.5))
            ns, nbw, ndb = evaluate(nu, nv)
            if np.isfinite(ns) and ns + 1e-9 >= score:
                u, v, score, bw, db = nu, nv, ns, nbw, ndb
                accepted = True
                break
        if not accepted:
            break
        if abs(du) + abs(dv) < 1e-3:
            break

    return float(u), float(v), float(score)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    sa = A - G
    sb = B - G
    a = (nd.gaussian_filter(sa, 0.80, mode='nearest') -
         nd.gaussian_filter(sa, 4.0, mode='nearest'))
    b = (nd.gaussian_filter(sb, 0.80, mode='nearest') -
         nd.gaussian_filter(sb, 4.0, mode='nearest'))

    b_spl = nd.spline_filter(b, order=3, mode='nearest')
    cnt = _phase_candidates(a, b)
    uc0, vc0 = _central_phase(a, b)

    ug, vg, _ = _fit_const(a, b_spl, cnt, 13.0, iters=6)
    if not (np.isfinite(ug) and np.isfinite(vg)):
        return 0.0, 0.0

    starts = [(ug, vg), (uc0, vc0)]

    u10, v10, _ = _fit_const(a, b_spl, starts, 10.0, iters=6)
    if (not (np.isfinite(u10) and np.isfinite(v10)) or
            abs(u10 - ug) > 3.5 or abs(v10 - vg) > 3.5):
        u10, v10 = ug, vg

    un, vn, _ = _fit_const(
        a, b_spl, [(u10, v10), (ug, vg), (uc0, vc0)], 7.5, iters=6
    )
    if (not (np.isfinite(un) and np.isfinite(vn)) or
            abs(un - ug) > 3.5 or abs(vn - vg) > 3.5):
        un, vn = u10, v10

    # Tighter compact candidate: initialized only from the established
    # compact/medium fits, and admitted later only with a clear central gain.
    uc6, vc6, _ = _fit_const(
        a, b_spl, [(un, vn), (u10, v10)], 6.0, iters=6
    )
    if (not (np.isfinite(uc6) and np.isfinite(vc6)) or
            np.hypot(uc6 - un, vc6 - vn) > 1.8 or
            abs(uc6 - ug) > 3.5 or abs(vc6 - vg) > 3.5):
        uc6, vc6 = un, vn

    raw_b_spl = nd.spline_filter(sb, order=5, mode='nearest')

    uw, vw, sw = _raw_central_refine(sa, raw_b_spl, ug, vg, iters=3)
    u10r, v10r, s10 = _raw_central_refine(sa, raw_b_spl, u10, v10, iters=3)
    um, vm, sm = _raw_central_refine(sa, raw_b_spl, un, vn, iters=3)
    u6r, v6r, s6 = _raw_central_refine(sa, raw_b_spl, uc6, vc6, iters=3)

    bu, bv, bs = uw, vw, sw

    if (np.isfinite(s10) and np.isfinite(bs) and s10 > bs + 1.0e-3 and
            abs(u10r - ug) < 3.5 and abs(v10r - vg) < 3.5):
        bu, bv, bs = u10r, v10r, s10

    if (np.isfinite(sm) and np.isfinite(bs) and sm > bs + 1.0e-3 and
            abs(um - ug) < 3.5 and abs(vm - vg) < 3.5):
        bu, bv, bs = um, vm, sm

    if (np.isfinite(s6) and np.isfinite(bs) and s6 > bs + 1.5e-3 and
            np.hypot(u6r - bu, v6r - bv) < 1.6 and
            np.hypot(u6r - un, v6r - vn) < 2.2):
        bu, bv, bs = u6r, v6r, s6

    p, sa_score = _fit_affine(a, b_spl, un, vn, sigma=10.0, iters=5)
    if p is not None and np.isfinite(sa_score):
        ua, va = float(p[0]), float(p[3])
        if (np.isfinite(ua) and np.isfinite(va) and
                abs(ua - bu) < 2.2 and abs(va - bv) < 2.2):
            uar, var, sr = _raw_central_refine(
                sa, raw_b_spl, ua, va, iters=3
            )
            if (np.isfinite(sr) and np.isfinite(bs) and
                    sr > bs + 1.2e-3 and
                    abs(uar - bu) < 2.2 and abs(var - bv) < 2.2):
                bu, bv, bs = uar, var, sr

    if not (np.isfinite(bu) and np.isfinite(bv)):
        return (float(np.clip(ug, -9.5, 9.5)),
                float(np.clip(vg, -9.5, 9.5)))
    return float(np.clip(bu, -9.5, 9.5)), float(np.clip(bv, -9.5, 9.5))
