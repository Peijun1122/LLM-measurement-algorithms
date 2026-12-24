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
    Yf, Xf = np.mgrid[:n, :n].astype(float)
    r2 = (Xf - c) ** 2 + (Yf - c) ** 2
    wp = np.exp(-r2 / (2.0 * 14.0 ** 2))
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


def _const_fit(a, b_spl, cands):
    c = 63.5
    k, nc = 24, 80
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    w = np.exp(-r2 / (2.0 * 13.0 ** 2))
    sw = float(w.sum()) + 1e-12
    ac = a[k:k + nc, k:k + nc]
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
            return -2.0, bw, db, vb, 0.0
        num = float((w * da * db).sum())
        sc = num / np.sqrt(va * vb + 1e-18)
        if not np.isfinite(sc):
            sc = -2.0
        return sc, bw, db, vb, num

    u, v, best = 0.0, 0.0, -2.0
    for uu, vv in cands:
        sc, _, _, _, _ = evaluate(uu, vv)
        if np.isfinite(sc) and sc > best:
            best, u, v = sc, float(uu), float(vv)

    score, bw, db, vb, num = evaluate(u, v)
    for _ in range(6):
        if vb <= 1e-14 or not np.isfinite(score):
            break
        gain = float(np.clip(num / (vb + 1e-15), 0.08, 10.0))
        gy, gx = np.gradient(bw)
        gx = gx - float((w * gx).sum() / sw)
        gy = gy - float((w * gy).sum() / sw)
        gxf = (gain * gx).ravel()
        gyf = (gain * gy).ravel()
        r = gain * db - da
        rf = r.ravel()
        scn = np.sqrt(float((w * r * r).sum()) / sw) + 1e-8
        wt = (w / (1.0 + (r / (2.5 * scn)) ** 2)).ravel()

        hxx = float(np.dot(wt, gxf * gxf)) + 1e-10
        hxy = float(np.dot(wt, gxf * gyf))
        hyy = float(np.dot(wt, gyf * gyf)) + 1e-10
        rx = -float(np.dot(wt, gxf * rf))
        ry = -float(np.dot(wt, gyf * rf))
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
            ns, nbw, ndb, nvb, nnum = evaluate(nu, nv)
            if np.isfinite(ns) and ns + 1e-9 >= score:
                u, v = nu, nv
                score, bw, db, vb, num = ns, nbw, ndb, nvb, nnum
                accepted = True
                break
        if not accepted:
            break
        if abs(du) + abs(dv) < 1.5e-3:
            break
    return float(u), float(v), float(score)


def _affine_fit(a, b_spl, u0, v0):
    c = 63.5
    k, nc = 26, 76
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    w = np.exp(-r2 / (2.0 * 12.5 ** 2))
    sw = float(w.sum()) + 1e-12
    xn = (X - c) / 20.0
    yn = (Y - c) / 20.0
    ac = a[k:k + nc, k:k + nc]
    da = ac - float((w * ac).sum() / sw)
    va = float((w * da * da).sum())
    if va <= 1e-14:
        return None

    def evaluate(p):
        U = p[0] + p[1] * xn + p[2] * yn
        V = p[3] + p[4] * xn + p[5] * yn
        if np.max(np.abs(U)) > 14.0 or np.max(np.abs(V)) > 14.0:
            return -2.0, None
        coords = [Y + V, X + U]
        bw = nd.map_coordinates(
            b_spl, coords, order=3, mode='nearest', prefilter=False
        )
        db = bw - float((w * bw).sum() / sw)
        vb = float((w * db * db).sum())
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, None
        num = float((w * da * db).sum())
        sc = num / np.sqrt(va * vb + 1e-18)
        if not np.isfinite(sc):
            return -2.0, None
        gain = float(np.clip(num / (vb + 1e-18), 0.08, 10.0))
        return sc, (bw, db, vb, gain)

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    score, dat = evaluate(p)
    if dat is None:
        return None

    for _ in range(6):
        bw, db, vb, gain = dat
        if vb <= 1e-14 or not np.isfinite(score):
            break
        gy, gx = np.gradient(bw)
        r = gain * db - da
        rf = r.ravel()
        scn = np.sqrt(float((w * r * r).sum()) / sw) + 1e-8
        wt = (w / (1.0 + (r / (2.5 * scn)) ** 2)).ravel()

        cols = (gx, gx * xn, gx * yn, gy, gy * xn, gy * yn)
        J = np.empty((wt.size, 6), float)
        for jj, col in enumerate(cols):
            cc = col - float((w * col).sum() / sw)
            J[:, jj] = (gain * cc).ravel()

        H = J.T @ (J * wt[:, None])
        rhs = -(J.T @ (wt * rf))

        base = max(0.5 * (H[0, 0] + H[3, 3]), 1e-8)
        H[0, 0] += 1e-7 * base
        H[3, 3] += 1e-7 * base
        lam = 0.02 * base
        for ii in (1, 2, 4, 5):
            H[ii, ii] += lam
        try:
            dp = np.linalg.solve(H + np.eye(6) * 1e-10, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break

        lim = np.array([0.50, 0.45, 0.45, 0.50, 0.45, 0.45], float)
        ratio = float(np.max(np.abs(dp) / lim))
        if ratio > 1.0:
            dp /= ratio

        accepted = False
        for sh in (1.0, 0.45, 0.18):
            q = p + sh * dp
            q[0] = float(np.clip(q[0], -9.8, 9.8))
            q[3] = float(np.clip(q[3], -9.8, 9.8))
            q[1] = float(np.clip(q[1], -3.5, 3.5))
            q[2] = float(np.clip(q[2], -3.5, 3.5))
            q[4] = float(np.clip(q[4], -3.5, 3.5))
            q[5] = float(np.clip(q[5], -3.5, 3.5))
            ns, ndat = evaluate(q)
            if ndat is not None and ns > score + 1e-7:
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
    if not (np.isfinite(u) and np.isfinite(v)):
        return -2.0
    if abs(u) > 12.5 or abs(v) > 12.5:
        return -2.0
    k, n = 52, 24
    Y, X = np.mgrid[k:k + n, k:k + n].astype(float)
    ac = a[k:k + n, k:k + n]
    da = ac - float(ac.mean())
    va = float(np.dot(da.ravel(), da.ravel()))
    if va <= 1e-14:
        return -2.0
    bw = nd.map_coordinates(
        b_spl, [Y + v, X + u], order=3, mode='nearest', prefilter=False
    )
    db = bw - float(bw.mean())
    vb = float(np.dot(db.ravel(), db.ravel()))
    if vb <= 1e-14 or not np.isfinite(vb):
        return -2.0
    s = float(np.dot(da.ravel(), db.ravel())) / np.sqrt(va * vb + 1e-18)
    return s if np.isfinite(s) else -2.0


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

    cands = _phase_candidates(a, b)
    b_spl = nd.spline_filter(b, order=3, mode='nearest')
    ug, vg, wide_score = _const_fit(a, b_spl, cands)
    if not (np.isfinite(ug) and np.isfinite(vg)):
        return 0.0, 0.0

    # An affine field can absorb shear without moving the centre away from
    # the local motion. Use it only when the independent central box confirms it.
    p = _affine_fit(a, b_spl, ug, vg)
    if p is not None:
        uc, vc = float(p[0]), float(p[3])
        if np.isfinite(uc) and np.isfinite(vc):
            drift = np.hypot(uc - ug, vc - vg)
            if 0.05 < drift < 3.0:
                s_const = _central_score(a, b_spl, ug, vg)
                s_aff = _central_score(a, b_spl, uc, vc)
                if np.isfinite(s_aff) and np.isfinite(s_const) and \
                        s_aff > s_const + 0.0035:
                    ug, vg = uc, vc

    if not (np.isfinite(ug) and np.isfinite(vg)):
        return 0.0, 0.0
    return float(np.clip(ug, -9.5, 9.5)), float(np.clip(vg, -9.5, 9.5))
