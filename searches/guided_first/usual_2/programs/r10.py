import numpy as np
from scipy import ndimage as nd


def _band(x):
    return (nd.gaussian_filter(x, 0.75, mode='nearest') -
            nd.gaussian_filter(x, 4.0, mode='nearest'))


def _peak(C, R=10):
    n = C.shape[0]
    z = n // 2
    S = C[z - R:z + R + 1, z - R:z + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))

    def off(l, c, r):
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

    ox = off(S[j, i - 1], S[j, i], S[j, i + 1])
    oy = off(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(i - R + ox), float(j - R + oy)


def _global_shift(a, b, b_spl):
    n = 128
    Yf, Xf = np.mgrid[:n, :n].astype(float)
    c = 63.5
    wp = np.exp(-((Xf - c) ** 2 + (Yf - c) ** 2) / (2.0 * 14.0 ** 2))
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
        bw = nd.map_coordinates(b_spl, [Y + v, X + u], order=3,
                                mode='nearest', prefilter=False)
        bwf = bw.ravel()
        db = bwf - float(np.dot(wf, bwf) / sw)
        vb = float(np.dot(wf, db * db))
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db
        return float(np.dot(wf, da * db)) / np.sqrt(norm_a * vb + 1e-18), bw, db

    u, v, best = 0.0, 0.0, -2.0
    for uu, vv in cands:
        s, _, _ = evaluate(uu, vv)
        if np.isfinite(s) and s > best:
            best, u, v = s, uu, vv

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
        H = np.array([[hxx + 1e-8 * (hxx + hyy), hxy],
                      [hxy, hyy + 1e-8 * (hxx + hyy)]])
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
        if ns > score:
            score, bw, db = ns, nbw, ndb
        if abs(du) + abs(dv) < 2e-3:
            break
    return float(u), float(v)


def _local_norm(x):
    v = nd.gaussian_filter(x * x, 10.0, mode='nearest', truncate=2.5)
    floor = 0.20 * float(np.mean(v)) + 1e-12
    return x / np.sqrt(v + floor)


def _down(x):
    return nd.gaussian_filter(x, 0.7, mode='nearest', truncate=2.5)[::2, ::2]


def _lk_level(a, b, U, V, sigma, order, niter, max_step,
              smooth, prefiltered, spl_b=None):
    h, w = a.shape
    Y, X = np.mgrid[:h, :w].astype(float)
    gya, gxa = np.gradient(a)
    bb = spl_b if prefiltered else b

    for _ in range(niter):
        kw = dict(order=order, mode='nearest', prefilter=False) if prefiltered \
            else dict(order=order, mode='nearest')
        bw = nd.map_coordinates(bb, [Y + V, X + U], **kw)
        gxb = np.gradient(bw, axis=1)
        gyb = np.gradient(bw, axis=0)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)
        r = bw - a

        med = float(np.median(r))
        mad = float(np.median(np.abs(r - med)))
        sc = max(1.4826 * mad, 0.35)
        wr = 1.0 / (1.0 + (r / (3.0 * sc)) ** 2)

        gs = dict(sigma=sigma, mode='nearest', truncate=2.5)
        Gxx = nd.gaussian_filter(wr * gx * gx, **gs)
        Gxy = nd.gaussian_filter(wr * gx * gy, **gs)
        Gyy = nd.gaussian_filter(wr * gy * gy, **gs)
        bx = nd.gaussian_filter(wr * gx * r, **gs)
        by = nd.gaussian_filter(wr * gy * r, **gs)

        tr = Gxx + Gyy
        reg = 1e-3 * tr + 1e-6
        A = Gxx + reg
        B = Gxy
        C = Gyy + reg
        det = A * C - B * B
        good = np.abs(det) > 1e-12
        sd = np.where(good, det, 1.0)
        du = np.where(good, -(C * bx - B * by) / sd, 0.0)
        dv = np.where(good, -(-B * bx + A * by) / sd, 0.0)

        mag = np.hypot(du, dv)
        fac = np.minimum(1.0, max_step / (mag + 1e-9))
        du *= fac
        dv *= fac

        if smooth > 0:
            du = nd.gaussian_filter(du, smooth, mode='nearest', truncate=2.0)
            dv = nd.gaussian_filter(dv, smooth, mode='nearest', truncate=2.0)

        U = np.clip(U + du, -12.0, 12.0)
        V = np.clip(V + dv, -12.0, 12.0)
        if float(np.max(np.abs(du)) + np.max(np.abs(dv))) < 0.006:
            break
    return U, V


def _up2(F):
    Z = nd.zoom(F, 2.0, order=1, mode='nearest')
    return 2.0 * Z


def _residual_gn(a, b_spl, U, V):
    k, nc = 44, 40
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    w = np.exp(-r2 / (2.0 * 7.5 ** 2))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12
    ac = a[k:k + nc, k:k + nc]
    da = (ac - float((w * ac).sum() / sw)).ravel()
    norm_a = float(np.dot(wf, da * da)) + 1e-12
    Uc = U[k:k + nc, k:k + nc]
    Vc = V[k:k + nc, k:k + nc]

    def evaluate(du, dv):
        bw = nd.map_coordinates(
            b_spl, [Y + Vc + dv, X + Uc + du],
            order=3, mode='nearest', prefilter=False
        )
        bwf = bw.ravel()
        db = bwf - float(np.dot(wf, bwf) / sw)
        vb = float(np.dot(wf, db * db))
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db, vb
        return float(np.dot(wf, da * db)) / np.sqrt(norm_a * vb + 1e-18), bw, db, vb

    du = dv = 0.0
    score, bw, db, vb = evaluate(0.0, 0.0)
    for _ in range(4):
        if vb <= 1e-14 or not np.isfinite(score):
            break
        gain = float(np.dot(wf, da * db)) / (vb + 1e-15)
        if not np.isfinite(gain) or gain <= 0.02:
            break
        gain = float(np.clip(gain, 0.05, 12.0))
        gy, gx = np.gradient(bw)
        gx = (gain * gx).ravel()
        gy = (gain * gy).ravel()
        r = gain * db - da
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
            st = np.linalg.solve(H, np.array([rx, ry]))
        except np.linalg.LinAlgError:
            break
        su, sv = float(st[0]), float(st[1])
        if not (np.isfinite(su) and np.isfinite(sv)):
            break
        nn = np.hypot(su, sv)
        if nn > 0.5:
            su *= 0.5 / nn
            sv *= 0.5 / nn
        accepted = False
        for sh in (1.0, 0.4):
            nu, nv = du + sh * su, dv + sh * sv
            ns, nbw, ndb, nvb = evaluate(nu, nv)
            if ns + 1e-7 >= score:
                du, dv = nu, nv
                score, bw, db, vb = ns, nbw, ndb, nvb
                accepted = True
                break
        if not accepted or abs(su) + abs(sv) < 1.5e-3:
            break
    return float(du), float(dv)


def _score_const(a, b_spl, u, v, sigma=8.5):
    k, nc = 40, 48
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    w = np.exp(-r2 / (2.0 * sigma * sigma))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12
    ac = a[k:k + nc, k:k + nc]
    da = (ac - float((w * ac).sum() / sw)).ravel()
    va = float(np.dot(wf, da * da))
    if va <= 1e-14:
        return -2.0
    bw = nd.map_coordinates(
        b_spl, [Y + v, X + u], order=3, mode='nearest', prefilter=False
    ).ravel()
    db = bw - float(np.dot(wf, bw) / sw)
    vb = float(np.dot(wf, db * db))
    if vb <= 1e-14:
        return -2.0
    return float(np.dot(wf, da * db)) / np.sqrt(va * vb + 1e-18)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    a = _band(A - G)
    b = _band(B - G)

    b_spl = nd.spline_filter(b, order=3, mode='nearest')
    ug, vg = _global_shift(a, b, b_spl)

    # Locally contrast-normalised images for dense registration.
    an = _local_norm(a)
    bn = _local_norm(b)

    a64, b64 = _down(an), _down(bn)
    a32, b32 = _down(a64), _down(b64)

    U = np.full((32, 32), ug / 4.0, float)
    V = np.full((32, 32), vg / 4.0, float)

    U, V = _lk_level(a32, b32, U, V, sigma=3.4, order=1,
                     niter=6, max_step=1.0, smooth=0.75, prefiltered=False)

    U, V = _up2(U), _up2(V)
    U, V = _lk_level(a64, b64, U, V, sigma=4.2, order=1,
                     niter=4, max_step=0.7, smooth=0.75, prefiltered=False)

    bn_spl = nd.spline_filter(bn, order=3, mode='nearest')
    U, V = _up2(U), _up2(V)
    U, V = _lk_level(an, bn, U, V, sigma=5.0, order=3,
                     niter=3, max_step=0.45, smooth=0.8,
                     prefiltered=True, spl_b=bn_spl)

    # Exact central 10x10 mean of the dense displacement field.
    u_mean = float(np.mean(U[59:69, 59:69]))
    v_mean = float(np.mean(V[59:69, 59:69]))

    du, dv = _residual_gn(a, b_spl, U, V)
    uf, vf = u_mean + du, v_mean + dv

    if not (np.isfinite(uf) and np.isfinite(vf)):
        return float(ug), float(vg)
    if abs(uf) > 10.0 or abs(vf) > 10.0:
        return float(ug), float(vg)

    # Keep the dense-field estimate only if it improves the central match.
    s_dense = _score_const(a, b_spl, uf, vf)
    s_glob = _score_const(a, b_spl, ug, vg)
    if (not np.isfinite(s_dense)) or s_dense < s_glob + 2e-4:
        return float(ug), float(vg)

    return float(np.clip(uf, -10.0, 10.0)), float(np.clip(vf, -10.0, 10.0))
