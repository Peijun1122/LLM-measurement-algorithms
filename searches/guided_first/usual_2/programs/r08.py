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


def _peak2d(C, R=10):
    n = C.shape[0]
    z = n // 2
    S = C[z - R:z + R + 1, z - R:z + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    ox = _axis_off(S[j, i - 1], S[j, i], S[j, i + 1])
    oy = _axis_off(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(i - R + ox), float(j - R + oy)


def _detect(img, ylo, yhi, xlo, xhi, cap=1800):
    med = float(np.median(img))
    sig = 1.4826 * float(np.median(np.abs(img - med))) + 1e-9
    thr = med + 1.05 * sig
    mx = nd.maximum_filter(img, size=3, mode='nearest')
    mask = np.zeros(img.shape, dtype=bool)
    sub = img[ylo:yhi, xlo:xhi]
    mask[ylo:yhi, xlo:xhi] = (sub >= mx[ylo:yhi, xlo:xhi] - 1e-12) & (sub > thr)
    yy, xx = np.nonzero(mask)
    gy, gx = np.mgrid[-1:2, -1:2].astype(float)
    out = []
    n = img.shape[0]
    for y, x in zip(yy, xx):
        if y < 2 or x < 2 or y >= n - 2 or x >= n - 2:
            continue
        p = img[y - 1:y + 2, x - 1:x + 2]
        w = np.maximum(p, 0.0)
        s = float(w.sum())
        if s <= 1e-10:
            ox = oy = 0.0
        else:
            ox = float((w * gx).sum() / s)
            oy = float((w * gy).sum() / s)
            ox = float(np.clip(ox, -0.6, 0.6))
            oy = float(np.clip(oy, -0.6, 0.6))
        snr = float((img[y, x] - med) / sig)
        out.append((x + ox, y + oy, snr))
    if len(out) == 0:
        return np.zeros((0, 3), float)
    arr = np.asarray(out, float)
    if len(arr) > cap:
        order = np.argsort(-arr[:, 2])[:cap]
        arr = arr[order]
    return arr


def _constant_fit(a, b_spl, cands):
    k = 28
    nc = 72
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    w = np.exp(-r2 / (2.0 * 13.0 ** 2))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12
    af = a[k:k + nc, k:k + nc].ravel()
    da = af - float(np.dot(wf, af) / sw)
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

    # score candidates on a slightly narrower central context
    ks, ns = 36, 56
    Ys, Xs = np.mgrid[ks:ks + ns, ks:ks + ns].astype(float)
    r2s = (Xs - 63.5) ** 2 + (Ys - 63.5) ** 2
    ws = np.exp(-r2s / (2.0 * 11.5 ** 2))
    wsf = ws.ravel()
    sws = float(wsf.sum()) + 1e-12
    afs = a[ks:ks + ns, ks:ks + ns].ravel()
    das = afs - float(np.dot(wsf, afs) / sws)
    nsa = float(np.dot(wsf, das * das)) + 1e-12

    u, v, best_s = 0.0, 0.0, -2.0
    for uc, vc in cands:
        bwf = nd.map_coordinates(
            b_spl, [Ys + vc, Xs + uc], order=3, mode='nearest',
            prefilter=False
        ).ravel()
        db = bwf - float(np.dot(wsf, bwf) / sws)
        vb = float(np.dot(wsf, db * db))
        if vb > 1e-14:
            s = float(np.dot(wsf, das * db)) / np.sqrt(nsa * vb + 1e-18)
        else:
            s = -2.0
        if np.isfinite(s) and s > best_s:
            best_s, u, v = s, uc, vc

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
            step = np.linalg.solve(H, np.array([rx, ry]))
        except np.linalg.LinAlgError:
            break
        du, dv = float(step[0]), float(step[1])
        if not (np.isfinite(du) and np.isfinite(dv)):
            break
        st = np.hypot(du, dv)
        if st > 0.65:
            du *= 0.65 / st
            dv *= 0.65 / st
        nu = float(np.clip(u + du, -9.5, 9.5))
        nv = float(np.clip(v + dv, -9.5, 9.5))
        nsco, nbw, ndb = evaluate(nu, nv)
        if nsco + 1e-8 < score:
            nu, nv = u + 0.35 * du, v + 0.35 * dv
            nsco, nbw, ndb = evaluate(nu, nv)
            if nsco + 1e-8 < score:
                break
        u, v = nu, nv
        if nsco > score:
            score, bw, db = nsco, nbw, ndb
        if abs(du) + abs(dv) < 2e-3:
            break
    return float(u), float(v)


def _match(pa, pb, coef, rmax, rad, margin):
    if len(pa) == 0 or len(pb) == 0:
        return np.zeros((0, 7), float)
    bx = pb[:, 0]
    by = pb[:, 1]
    best_for_b = {}
    for i in range(len(pa)):
        x, y = pa[i, 0], pa[i, 1]
        xr, yr = x - 63.5, y - 63.5
        if xr * xr + yr * yr > rmax * rmax:
            continue
        xn, yn = xr / 20.0, yr / 20.0
        px = coef[0, 0] + coef[1, 0] * xn + coef[2, 0] * yn
        py = coef[0, 1] + coef[1, 1] * xn + coef[2, 1] * yn
        tx, ty = x + px, y + py
        d2 = (bx - tx) ** 2 + (by - ty) ** 2
        j = int(np.argmin(d2))
        dj2 = float(d2[j])
        d = np.sqrt(max(dj2, 0.0))
        if d >= rad:
            continue
        if len(d2) > 1:
            d2[j] = np.inf
            j2 = int(np.argmin(d2))
            dsec = np.sqrt(max(float(d2[j2]), 0.0))
        else:
            dsec = 1e9
        marg = dsec - d
        if marg < margin:
            continue
        conf = float(np.clip(marg / 1.2, 0.2, 1.0))
        old = best_for_b.get(j)
        if old is None or d < old[0]:
            best_for_b[j] = (d, i, conf)

    rows = []
    for j, (d, i, conf) in best_for_b.items():
        du = float(pb[j, 0] - pa[i, 0])
        dv = float(pb[j, 1] - pa[i, 1])
        rows.append((pa[i, 0], pa[i, 1], du, dv,
                     pa[i, 2], pb[j, 2], conf))
    if len(rows) == 0:
        return np.zeros((0, 7), float)
    return np.asarray(rows, float)


def _fit_affine(pts, spatial_sigma=20.0):
    N = len(pts)
    if N < 4:
        return None
    x = pts[:, 0]
    y = pts[:, 1]
    du = pts[:, 2]
    dv = pts[:, 3]
    xn = (x - 63.5) / 20.0
    yn = (y - 63.5) / 20.0
    D = np.column_stack([np.ones(N), xn, yn])
    Y = np.column_stack([du, dv])
    r2 = (x - 63.5) ** 2 + (y - 63.5) ** 2
    spatial = np.exp(-r2 / (2.0 * spatial_sigma ** 2))
    snr = np.minimum(pts[:, 4], pts[:, 5])
    qual = np.clip(snr - 0.7, 0.15, 8.0)
    base = spatial * qual * pts[:, 6]
    if base.sum() <= 1e-10:
        return None

    ridge_g = 0.015 if N < 8 else 0.006
    w = base.copy()
    coef = np.zeros((3, 2), float)
    for _ in range(4):
        sw = float(w.sum()) + 1e-12
        H = D.T @ (D * w[:, None])
        H = H + np.diag([1e-8 * sw, ridge_g * sw, ridge_g * sw]) + 1e-11
        rhs = D.T @ (w[:, None] * Y)
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(coef)):
            return None
        res = D @ coef - Y
        rn = np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2)
        scale = max(1.4826 * float(np.median(rn)), 0.12)
        rob = 1.0 / (1.0 + (rn / (3.0 * scale)) ** 2)
        w = base * rob

    sw = float(w.sum()) + 1e-12
    H = D.T @ (D * w[:, None])
    H = H + np.diag([1e-8 * sw, ridge_g * sw, ridge_g * sw]) + 1e-11
    rhs = D.T @ (w[:, None] * Y)
    try:
        coef = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coef)):
        return None
    res = D @ coef - Y
    rn = np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2)
    scale = max(1.4826 * float(np.median(rn)), 0.12)
    good = rn < max(0.55, 3.0 * scale)
    nin = int(np.sum(good))
    wsum = float((base * good).sum())
    if nin < 4 or wsum <= 1e-8:
        return None
    return coef, nin, wsum, scale


def _field_score(a, b_spl, U, V, k, nc, sigma):
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    w = np.exp(-r2 / (2.0 * sigma * sigma))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12
    af = a[k:k + nc, k:k + nc].ravel()
    da = af - float(np.dot(wf, af) / sw)
    va = float(np.dot(wf, da * da))
    if va <= 1e-14:
        return -2.0
    bw = nd.map_coordinates(b_spl, [Y + V, X + U], order=3,
                            mode='nearest', prefilter=False).ravel()
    db = bw - float(np.dot(wf, bw) / sw)
    vb = float(np.dot(wf, db * db))
    if vb <= 1e-14:
        return -2.0
    return float(np.dot(wf, da * db)) / np.sqrt(va * vb + 1e-18)


def _residual_gn(a, b_spl, U0, V0, k=42, nc=44, sigma=11.0):
    Y, X = np.mgrid[k:k + nc, k:k + nc].astype(float)
    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    w = np.exp(-r2 / (2.0 * sigma * sigma))
    wf = w.ravel()
    sw = float(wf.sum()) + 1e-12
    af = a[k:k + nc, k:k + nc].ravel()
    da = af - float(np.dot(wf, af) / sw)
    va = float(np.dot(wf, da * da)) + 1e-12

    def evaluate(du, dv):
        bw = nd.map_coordinates(
            b_spl, [Y + V0 + dv, X + U0 + du],
            order=3, mode='nearest', prefilter=False
        )
        bwf = bw.ravel()
        db = bwf - float(np.dot(wf, bwf) / sw)
        vb = float(np.dot(wf, db * db))
        if vb <= 1e-14 or not np.isfinite(vb):
            return -2.0, bw, db
        return float(np.dot(wf, da * db)) / np.sqrt(va * vb + 1e-18), bw, db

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
        su, sv = float(step[0]), float(step[1])
        if not (np.isfinite(su) and np.isfinite(sv)):
            break
        st = np.hypot(su, sv)
        if st > 0.35:
            su *= 0.35 / st
            sv *= 0.35 / st
        ns, nbw, ndb = evaluate(du + su, dv + sv)
        if ns + 1e-7 < score:
            su *= 0.4
            sv *= 0.4
            ns, nbw, ndb = evaluate(du + su, dv + sv)
            if ns + 1e-7 < score:
                break
        du += su
        dv += sv
        score, bw, db = ns, nbw, ndb
        if score > best_s:
            best_s, best_u, best_v = score, du, dv
        if abs(su) + abs(sv) < 2e-3:
            break
    return float(best_u), float(best_v), float(best_s)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    sa = A - G
    sb = B - G
    a = nd.gaussian_filter(sa, 0.75) - nd.gaussian_filter(sa, 4.0)
    b = nd.gaussian_filter(sb, 0.75) - nd.gaussian_filter(sb, 4.0)

    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    wp = np.exp(-r2 / (2.0 * 14.0 ** 2))
    swp = float(wp.sum()) + 1e-12
    aw = wp * (a - float((wp * a).sum() / swp))
    bw = b - float((wp * b).sum() / swp)
    P = np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)
    mag = np.abs(P)
    mm = float(mag.mean()) + 1e-15

    cands = [(0.0, 0.0)]
    for reg in (0.02, 0.15, 0.8, 25.0):
        C = np.fft.fftshift(np.fft.ifft2(P / (mag + reg * mm)).real)
        uu, vv = _peak2d(C, 10)
        cands.append((float(np.clip(uu, -9.5, 9.5)),
                      float(np.clip(vv, -9.5, 9.5))))

    b_spl = nd.spline_filter(b, order=3, mode='nearest')
    ug, vg = _constant_fit(a, b_spl, cands)
    coef = np.array([[ug, vg], [0.0, 0.0], [0.0, 0.0]], float)

    pa = _detect(a, 24, 104, 24, 104)
    pb = _detect(b, 13, 115, 13, 115)

    # First local pass around the central phase-correlation shift.
    p1 = _match(pa, pb, coef, rmax=18.0, rad=3.7, margin=0.55)
    fit1 = _fit_affine(p1, spatial_sigma=16.0) if len(p1) >= 5 else None
    if fit1 is not None:
        coef = fit1[0]

    # Second pass uses the locally predicted displacement for matching.
    p2 = _match(pa, pb, coef, rmax=30.0, rad=3.2, margin=0.65)
    fit2 = _fit_affine(p2, spatial_sigma=20.0) if len(p2) >= 5 else None
    if fit2 is not None:
        coef = fit2[0]
    elif fit1 is None:
        return float(ug), float(vg)

    uc, vc = float(coef[0, 0]), float(coef[0, 1])
    if not (np.isfinite(uc) and np.isfinite(vc)):
        return float(ug), float(vg)
    if abs(uc - ug) > 4.5 or abs(vc - vg) > 4.5:
        return float(ug), float(vg)

    # Central normalised-correlation refinement on top of the affine field.
    k, nc = 42, 44
    Yc, Xc = np.mgrid[k:k + nc, k:k + nc].astype(float)
    xn = (Xc - 63.5) / 20.0
    yn = (Yc - 63.5) / 20.0
    U0 = coef[0, 0] + coef[1, 0] * xn + coef[2, 0] * yn
    V0 = coef[0, 1] + coef[1, 1] * xn + coef[2, 1] * yn
    U0 = np.clip(U0, -11.0, 11.0)
    V0 = np.clip(V0, -11.0, 11.0)

    s_const = _field_score(a, b_spl, np.full((nc, nc), ug),
                           np.full((nc, nc), vg), k, nc, 11.0)
    du, dv, s_fin = _residual_gn(a, b_spl, U0, V0, k, nc, 11.0)

    if not (np.isfinite(du) and np.isfinite(dv) and np.isfinite(s_fin)):
        return float(ug), float(vg)
    if s_fin + 0.010 < s_const:
        return float(ug), float(vg)

    uf = uc + du
    vf = vc + dv
    if not (np.isfinite(uf) and np.isfinite(vf)):
        return float(ug), float(vg)
    if uf < -1.5 or uf > 9.5 or vf < -1.5 or vf > 9.5:
        return float(ug), float(vg)
    return float(uf), float(vf)
