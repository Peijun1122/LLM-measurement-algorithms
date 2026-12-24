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
    xa = (x - x.mean()) * h
    yb = (y - y.mean()) * h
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


def _fit_const(a, b_spl, starts, sigma, iters=6):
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
            b_spl, [Y + v, X + u], order=3, mode='nearest', prefilter=False
        )
        db = bw - float((w * bw).sum() / sw)
        vb = float((w * db * db).sum())
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db, 0.0
        num = float((w * da * db).sum())
        sc = num / np.sqrt(va * vb + 1e-18)
        if not np.isfinite(sc):
            sc = -2.0
        gain = float(np.clip(num / (vb + 1e-18), -20.0, 20.0))
        return sc, bw, db, gain

    u, v, score = 0.0, 0.0, -2.0
    for uu, vv in starts:
        sc, _, _, _ = evaluate(float(uu), float(vv))
        if np.isfinite(sc) and sc > score:
            u, v, score = float(uu), float(vv), float(sc)

    score, bw, db, gain = evaluate(u, v)
    for _ in range(iters):
        if not np.isfinite(score) or score <= -1.8:
            break
        gy, gx = np.gradient(bw)
        r = gain * db - da
        scn = np.sqrt(float((w * r * r).sum()) / sw) + 1e-8
        wt = (w / (1.0 + (r / (2.5 * scn)) ** 2)).ravel()
        gx = (gain * gx).ravel()
        gy = (gain * gy).ravel()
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
        for shf in (1.0, 0.45, 0.18):
            nu = float(np.clip(u + shf * du, -9.5, 9.5))
            nv = float(np.clip(v + shf * dv, -9.5, 9.5))
            ns, nbw, ndb, ngain = evaluate(nu, nv)
            if np.isfinite(ns) and ns + 1e-9 >= score:
                u, v, score, bw, db, gain = nu, nv, ns, nbw, ndb, ngain
                accepted = True
                break
        if not accepted:
            break
        if abs(du) + abs(dv) < 1.5e-3:
            break

    return float(u), float(v), float(score)


def _raw_central_refine(raw_a, raw_b_spl, u, v, iters=4):
    """Asymmetric background-subtracted central 24x24 ZNCC refinement."""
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
            order=3, mode='nearest', prefilter=False
        )
        db = bw - float(bw.mean())
        vb = float(np.dot(db.ravel(), db.ravel()))
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db, 0.0
        num = float(np.dot(da.ravel(), db.ravel()))
        sc = num / np.sqrt(va * vb + 1e-18)
        if not np.isfinite(sc):
            sc = -2.0
        gain = float(np.clip(num / (vb + 1e-18), -20.0, 20.0))
        return sc, bw, db, gain

    score, bw, db, gain = evaluate(u, v)
    if not np.isfinite(score) or score <= -1.8:
        return float(u), float(v), float(score)

    # Robust gain-corrected Gauss-Newton steps.
    for _ in range(iters):
        gy, gx = np.gradient(bw)
        r = gain * db - da
        scn = np.sqrt(float(np.mean(r * r))) + 1e-8
        wt = (1.0 / (1.0 + (r / (2.5 * scn)) ** 2)).ravel()
        gx = (gain * gx).ravel()
        gy = (gain * gy).ravel()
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
        for shf in (1.0, 0.4):
            nu = float(np.clip(u + shf * du, -9.5, 9.5))
            nv = float(np.clip(v + shf * dv, -9.5, 9.5))
            ns, nbw, ndb, ngain = evaluate(nu, nv)
            if np.isfinite(ns) and ns + 1e-9 >= score:
                u, v, score, bw, db, gain = nu, nv, ns, nbw, ndb, ngain
                accepted = True
                break
        if not accepted:
            break
        if abs(du) + abs(dv) < 1e-3:
            break

    # Two small unweighted corrections directly on the ZNCC objective.
    for _ in range(2):
        gy, gx = np.gradient(bw)
        r = gain * db - da
        gx = (gain * gx).ravel()
        gy = (gain * gy).ravel()
        rf = r.ravel()
        hxx = float(np.dot(gx, gx)) + 1e-10
        hxy = float(np.dot(gx, gy))
        hyy = float(np.dot(gy, gy)) + 1e-10
        rx = -float(np.dot(gx, rf))
        ry = -float(np.dot(gy, rf))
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
        if nn > 0.06:
            du *= 0.06 / nn
            dv *= 0.06 / nn
        accepted = False
        for shf in (1.0, 0.4):
            nu = float(np.clip(u + shf * du, -9.5, 9.5))
            nv = float(np.clip(v + shf * dv, -9.5, 9.5))
            ns, nbw, ndb, ngain = evaluate(nu, nv)
            if np.isfinite(ns) and ns + 1e-10 >= score:
                u, v, score, bw, db, gain = nu, nv, ns, nbw, ndb, ngain
                accepted = True
                break
        if not accepted or abs(du) + abs(dv) < 5e-4:
            break

    return float(u), float(v), float(score)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    sa = A - G
    sb = B - G
    a = nd.gaussian_filter(sa, 0.80, mode='nearest') - \
        nd.gaussian_filter(sa, 4.0, mode='nearest')
    b = nd.gaussian_filter(sb, 0.80, mode='nearest') - \
        nd.gaussian_filter(sb, 4.0, mode='nearest')

    b_spl = nd.spline_filter(b, order=3, mode='nearest')
    cnt = _phase_candidates(a, b)
    uc0, vc0 = _central_phase(a, b)
    us0, vs0 = _central_phase(a, b, 28)

    ug, vg, _ = _fit_const(a, b_spl, cnt, 13.0, iters=6)
    if not (np.isfinite(ug) and np.isfinite(vg)):
        return 0.0, 0.0

    starts = [(ug, vg), (uc0, vc0), (us0, vs0)]

    # Conservative intermediate aperture.
    u10, v10, _ = _fit_const(a, b_spl, starts, 10.0, iters=6)
    if (not (np.isfinite(u10) and np.isfinite(v10)) or
            abs(u10 - ug) > 3.5 or abs(v10 - vg) > 3.5):
        u10, v10 = ug, vg

    # Established compact aperture.
    un, vn, _ = _fit_const(
        a, b_spl, [(u10, v10), (ug, vg), (uc0, vc0), (us0, vs0)],
        7.5, iters=6
    )
    if (not (np.isfinite(un) and np.isfinite(vn)) or
            abs(un - ug) > 3.5 or abs(vn - vg) > 3.5):
        un, vn = u10, v10

    raw_b_spl = nd.spline_filter(sb, order=3, mode='nearest')
    uw, vw, sw = _raw_central_refine(sa, raw_b_spl, ug, vg)
    u10r, v10r, s10 = _raw_central_refine(sa, raw_b_spl, u10, v10)
    um, vm, sm = _raw_central_refine(sa, raw_b_spl, un, vn)

    bu, bv, bs = uw, vw, sw

    if (np.isfinite(s10) and np.isfinite(bs) and s10 > bs + 1.0e-3 and
            abs(u10r - ug) < 3.5 and abs(v10r - vg) < 3.5):
        bu, bv, bs = u10r, v10r, s10

    if (np.isfinite(sm) and np.isfinite(bs) and sm > bs + 1.0e-3 and
            abs(um - ug) < 3.5 and abs(vm - vg) < 3.5):
        bu, bv, bs = um, vm, sm

    if not (np.isfinite(bu) and np.isfinite(bv)):
        return float(np.clip(ug, -9.5, 9.5)), float(np.clip(vg, -9.5, 9.5))
    return float(np.clip(bu, -9.5, 9.5)), float(np.clip(bv, -9.5, 9.5))
