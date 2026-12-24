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


def _const_fit(a, b_spl, start, sigma, iters=5):
    c = 63.5
    R = int(np.clip(np.ceil(3.2 * sigma), 17, 48))
    k, ke = 64 - R, 64 + R
    Y, X = np.mgrid[k:ke, k:ke].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    w = np.exp(-r2 / (2.0 * sigma * sigma))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12
    ac = a[k:ke, k:ke]
    da0 = ac - float((w * ac).sum() / sw)
    va0 = float((w * da0 * da0).sum())
    if va0 <= 1e-14:
        return float(start[0]), float(start[1]), -2.0

    def evaluate(uu, vv):
        bw = nd.map_coordinates(
            b_spl, [Y + vv, X + uu], order=3, mode='nearest', prefilter=False
        )
        mb = float((w * bw).sum() / sw)
        db = bw - mb
        vb = float((w * db * db).sum())
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db, vb
        num = float((w * da0 * db).sum())
        sc = num / np.sqrt(va0 * vb + 1e-18)
        if not np.isfinite(sc):
            sc = -2.0
        return sc, bw, db, vb

    u = float(np.clip(start[0], -9.5, 9.5))
    v = float(np.clip(start[1], -9.5, 9.5))
    score, bw, db, vb = evaluate(u, v)

    for _ in range(iters):
        if vb <= 1e-14 or score <= -1.5:
            break
        num = float((w * da0 * db).sum())
        gain = np.clip(num / (vb + 1e-15), 0.08, 10.0)
        gy, gx = np.gradient(bw)
        gx = (gain * gx).ravel()
        gy = (gain * gy).ravel()
        r = gain * db - da0
        rf = r.ravel()
        scn = np.sqrt(float((w * r * r).sum()) / sw) + 1e-9
        wt = (w / (1.0 + (r / (2.5 * scn)) ** 2)).ravel()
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
        if nn > 0.7:
            du *= 0.7 / nn
            dv *= 0.7 / nn
        accepted = False
        for sh in (1.0, 0.45, 0.18):
            nu = float(np.clip(u + sh * du, -9.5, 9.5))
            nv = float(np.clip(v + sh * dv, -9.5, 9.5))
            ns, nbw, ndb, nvb = evaluate(nu, nv)
            if ns + 1e-7 >= score:
                u, v, score, bw, db, vb = nu, nv, ns, nbw, ndb, nvb
                accepted = True
                break
        if not accepted or abs(du) + abs(dv) < 1.5e-3:
            break
    return float(u), float(v), float(score)


def _affine_fit(a, b, b_spl, u0, v0):
    c = 63.5
    k, nc = 20, 88
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    w = np.exp(-r2 / (2.0 * 17.0 ** 2))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12

    Xn = (X - c) / 25.0
    Yn = (Y - c) / 25.0
    xnf = Xn.ravel()
    ynf = Yn.ravel()
    ac = a[k:k + nc, k:k + nc]
    da = (ac - float((w * ac).sum() / sw)).ravel()
    va = float(np.dot(wf, da * da))
    if va <= 1e-14:
        return None

    gx_img = np.gradient(b, axis=1)
    gy_img = np.gradient(b, axis=0)
    gxs = nd.spline_filter(gx_img, order=3, mode='nearest')
    gys = nd.spline_filter(gy_img, order=3, mode='nearest')

    def evaluate(p):
        U = p[0] + p[1] * Xn + p[2] * Yn
        V = p[3] + p[4] * Xn + p[5] * Yn
        if np.max(np.abs(U)) > 13.5 or np.max(np.abs(V)) > 13.5:
            return -2.0, None
        coords = [Y + V, X + U]
        bw = nd.map_coordinates(
            b_spl, coords, order=3, mode='nearest', prefilter=False
        )
        gxw = nd.map_coordinates(
            gxs, coords, order=3, mode='nearest', prefilter=False
        )
        gyw = nd.map_coordinates(
            gys, coords, order=3, mode='nearest', prefilter=False
        )
        bwf = bw.ravel()
        mb = float(np.dot(wf, bwf) / sw)
        db = bwf - mb
        vb = float(np.dot(wf, db * db))
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, None
        num = float(np.dot(wf, da * db))
        score = num / np.sqrt(va * vb + 1e-18)
        if not np.isfinite(score):
            return -2.0, None
        gain = float(np.clip(num / (vb + 1e-18), 0.08, 10.0))
        return score, (db, gxw.ravel(), gyw.ravel(), gain, vb)

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    score, dat = evaluate(p)
    if dat is None:
        return None

    for _ in range(6):
        db, gx, gy, gain, vb = dat
        r = gain * db - da
        scn = np.sqrt(float(np.dot(wf, r * r)) / sw) + 1e-8
        wt = wf / (1.0 + (r / (2.5 * scn)) ** 2)

        ax = gain * gx
        ay = gain * gy
        gx0 = ax - float(np.dot(wf, ax) / sw)
        gy0 = ay - float(np.dot(wf, ay) / sw)
        gxx = ax * xnf - float(np.dot(wf, ax * xnf) / sw)
        gxy = ax * ynf - float(np.dot(wf, ax * ynf) / sw)
        gyx = ay * xnf - float(np.dot(wf, ay * xnf) / sw)
        gyy = ay * ynf - float(np.dot(wf, ay * ynf) / sw)

        J = np.empty((wf.size, 6), float)
        J[:, 0] = gx0
        J[:, 1] = gxx
        J[:, 2] = gxy
        J[:, 3] = gy0
        J[:, 4] = gyx
        J[:, 5] = gyy

        H = J.T @ (J * wt[:, None])
        rhs = -(J.T @ (wt * r))

        base = max(0.5 * (H[0, 0] + H[3, 3]), 1e-8)
        H[0, 0] += 1e-7 * base
        H[3, 3] += 1e-7 * base
        lam = 0.012 * base
        for ii in (1, 2, 4, 5):
            H[ii, ii] += lam
        try:
            dp = np.linalg.solve(H + np.eye(6) * 1e-10, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break

        lim = np.array([0.45, 0.30, 0.30, 0.45, 0.30, 0.30], float)
        ratio = float(np.max(np.abs(dp) / lim))
        if ratio > 1.0:
            dp /= ratio

        accepted = False
        for sh in (1.0, 0.45, 0.18):
            q = p + sh * dp
            q[0] = float(np.clip(q[0], -9.5, 9.5))
            q[3] = float(np.clip(q[3], -9.5, 9.5))
            q[1] = float(np.clip(q[1], -2.5, 2.5))
            q[2] = float(np.clip(q[2], -2.5, 2.5))
            q[4] = float(np.clip(q[4], -2.5, 2.5))
            q[5] = float(np.clip(q[5], -2.5, 2.5))
            ns, ndat = evaluate(q)
            if ndat is not None and ns > score + 1e-6:
                p, score, dat = q, ns, ndat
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


def _central_score(a, b_spl, u, v):
    k, n = 52, 24
    Y, X = np.mgrid[k:k + n, k:k + n].astype(float)
    ac = a[k:k + n, k:k + n]
    da = (ac - ac.mean()).ravel()
    va = float(np.dot(da, da))
    if va <= 1e-14:
        return -2.0
    if not (np.isfinite(u) and np.isfinite(v)):
        return -2.0
    if abs(u) > 12.0 or abs(v) > 12.0:
        return -2.0
    bw = nd.map_coordinates(
        b_spl, [Y + v, X + u], order=3, mode='nearest', prefilter=False
    )
    db = (bw - bw.mean()).ravel()
    vb = float(np.dot(db, db))
    if vb <= 1e-14 or not np.isfinite(vb):
        return -2.0
    s = float(np.dot(da, db)) / np.sqrt(va * vb + 1e-18)
    return s if np.isfinite(s) else -2.0


def _phase_only_candidate(A, B):
    n = 48
    k = (128 - n) // 2
    x = np.asarray(A[k:k + n, k:k + n], float)
    y = np.asarray(B[k:k + n, k:k + n], float)
    w = np.outer(np.hanning(n), np.hanning(n))
    fa = np.fft.fft2((x - x.mean()) * w)
    fb = np.fft.fft2((y - y.mean()) * w)
    P = np.conj(fa) * fb
    C = np.fft.fftshift(np.fft.ifft2(P / (np.abs(P) + 1e-9)).real)
    j, i = np.unravel_index(C.argmax(), C.shape)
    j0, i0 = max(j - 1, 0), max(i - 1, 0)
    Pk = np.maximum(C[j0:j0 + 3, i0:i0 + 3], 0.0)
    yy, xx = np.mgrid[j0:j0 + Pk.shape[0], i0:i0 + Pk.shape[1]]
    s = float(Pk.sum()) + 1e-12
    u = float((Pk * xx).sum() / s - n // 2)
    v = float((Pk * yy).sum() / s - n // 2)
    return u, v


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    sa = A - G
    sb = B - G
    a = nd.gaussian_filter(sa, 0.78, mode='nearest') - \
        nd.gaussian_filter(sa, 4.0, mode='nearest')
    b = nd.gaussian_filter(sb, 0.78, mode='nearest') - \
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
    ug, vg, _ = _const_fit(a, b_spl, (0.0, 0.0), 13.0, iters=5)
    if not (np.isfinite(ug) and np.isfinite(vg)):
        return 0.0, 0.0

    # Wide constant fit from the correlation candidates.
    bestc, uc, vc = -2.0, ug, vg
    for uu, vv in cands:
        sc = _central_score(a, b_spl, uu, vv)
        if sc > bestc:
            bestc, uc, vc = sc, uu, vv
    uw, vw, _ = _const_fit(a, b_spl, (uc, vc), 13.0, iters=6)
    if np.isfinite(uw) and np.isfinite(vw) and abs(uw) < 10.0 and abs(vw) < 10.0:
        ug, vg = uw, vw

    candidates = [(float(ug), float(vg))]

    # Compact aperture: less bias in shear/vortices, less stable when sparse.
    try:
        un, vn, _ = _const_fit(a, b_spl, (ug, vg), 7.5, iters=8)
        if np.isfinite(un) and np.isfinite(vn) and \
                abs(un - ug) < 3.2 and abs(vn - vg) < 3.2:
            candidates.append((float(un), float(vn)))
    except Exception:
        pass

    # Robust affine displacement field; use only its value at the centre.
    try:
        p = _affine_fit(a, b, b_spl, ug, vg)
        if p is not None:
            ua, va = float(p[0]), float(p[3])
            if np.isfinite(ua) and np.isfinite(va) and \
                    abs(ua - ug) < 3.0 and abs(va - vg) < 3.0:
                candidates.append((ua, va))
    except Exception:
        pass

    # Independent textbook phase-only estimate, useful on dim/noisy windows.
    try:
        us, vs = _phase_only_candidate(A, B)
        if np.isfinite(us) and np.isfinite(vs):
            candidates.append((us, vs))
    except Exception:
        pass

    scores = [_central_score(a, b_spl, u, v) for u, v in candidates]
    i0 = int(np.argmax(scores))
    # Small tolerance prevents choosing pure noise over the stable estimate.
    if i0 != 0 and scores[i0] > scores[0] + 1.2e-3:
        uf, vf = candidates[i0]
    else:
        uf, vf = candidates[0]

    if not (np.isfinite(uf) and np.isfinite(vf)):
        return float(ug), float(vg)
    return float(np.clip(uf, -9.5, 9.5)), float(np.clip(vf, -9.5, 9.5))
