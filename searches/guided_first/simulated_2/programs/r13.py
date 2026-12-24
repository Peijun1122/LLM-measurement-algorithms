import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

_C = 63.5


def _off3(l, c, r):
    if l > 0.0 and c > 0.0 and r > 0.0:
        ll = np.log(l); lc = np.log(c); lr = np.log(r)
        den = 2.0 * lc - ll - lr
        if den > 1e-9:
            return float(np.clip(0.5 * (lr - ll) / den, -0.5, 0.5))
    d = l - 2.0 * c + r
    if d < -1e-12:
        return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    return 0.0


def _sub_arr(l, c, r):
    l = np.asarray(l, float)
    c = np.asarray(c, float)
    r = np.asarray(r, float)
    eps = 1e-7
    ll = np.log(np.maximum(l, eps))
    lc = np.log(np.maximum(c, eps))
    lr = np.log(np.maximum(r, eps))
    den = 2.0 * lc - ll - lr
    ok = (l > eps) & (c > eps) & (r > eps) & (den > 1e-9)
    off = np.where(ok, 0.5 * (lr - ll) / np.where(ok, den, 1.0), 0.0)
    d2 = l - 2.0 * c + r
    ok2 = (~ok) & (d2 < -1e-9)
    off2 = np.where(ok2, 0.5 * (l - r) / np.where(ok2, d2, -1.0), 0.0)
    return np.clip(np.where(ok, off, off2), -0.5, 0.5)


def _global_shift(a, b):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    w = np.exp(-r2 / (2.0 * 18.0 ** 2))
    aa = a * w
    bb = b * w
    aa -= aa.mean()
    bb -= bb.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2
    R = 10
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    py, px = c0 - R + j, c0 - R + i
    sx = _off3(C[py, px - 1], C[py, px], C[py, px + 1])
    sy = _off3(C[py - 1, px], C[py, px], C[py + 1, px])
    return float(px - c0 + sx), float(py - c0 + sy)


def _corr_patch(A, C, cy, cx, half, search):
    w = 2 * half + 1
    side = 2 * search + 1
    P = A[cy - half:cy + half + 1, cx - half:cx + half + 1]
    P = P - P.mean()
    pn = float(np.sqrt(np.sum(P * P))) + 1e-10
    y0 = cy - half - search
    x0 = cx - half - search
    R = C[y0:y0 + w + 2 * search, x0:x0 + w + 2 * search]
    V = sliding_window_view(R, (w, w)).reshape(-1, w * w)
    V = V - V.mean(axis=1, keepdims=True)
    vn = np.sqrt(np.einsum('ij,ij->i', V, V)) + 1e-10
    S = ((V @ P.ravel()) / (pn * vn)).reshape(side, side)
    jy, ix = np.unravel_index(int(np.argmax(S)), S.shape)
    q = float(S[jy, ix])
    edge = (ix == 0) or (ix == side - 1) or (jy == 0) or (jy == side - 1)
    if not edge:
        sx = _off3(float(S[jy, ix - 1]), q, float(S[jy, ix + 1]))
        sy = _off3(float(S[jy - 1, ix]), q, float(S[jy + 1, ix]))
    else:
        sx = 0.0
        sy = 0.0
    return float(ix - search + sx), float(jy - search + sy), q, edge


def _node_field(A, C, nodes, half, search):
    m = len(nodes)
    du = np.zeros((m, m))
    dv = np.zeros((m, m))
    qs = np.zeros((m, m))
    ed = np.zeros((m, m), bool)
    for j, cyf in enumerate(nodes):
        cy = int(round(float(cyf)))
        for i, cxf in enumerate(nodes):
            cx = int(round(float(cxf)))
            uu, vv, qq, ee = _corr_patch(A, C, cy, cx, half, search)
            du[j, i] = uu
            dv[j, i] = vv
            qs[j, i] = qq
            ed[j, i] = ee
    w = np.clip((qs - 0.08) / 0.50, 0.0, 1.0) ** 2
    w = np.where(ed, 0.16 * w, w)
    return du, dv, w


def _fuse_nodes(vals, weights, nodes, sig, lam, prior, Y, X):
    sw = nd.gaussian_filter(weights, sig, mode='nearest')
    sv = nd.gaussian_filter(weights * vals, sig, mode='nearest')
    out = (sv + lam * prior) / (sw + lam)
    n0 = float(nodes[0])
    step = float(nodes[1] - nodes[0])
    iy = (Y - n0) / step
    ix = (X - n0) / step
    return nd.map_coordinates(out, [iy, ix], order=1, mode='nearest')


def _dense_roi(a_r, C_r, search, ksize):
    n = a_r.shape[0]
    N = n * n
    side = 2 * search + 1
    aa2 = nd.uniform_filter(a_r * a_r, size=ksize, mode='nearest')
    floor = 0.015 * float(np.mean(aa2)) + 1e-12
    Cp = np.pad(C_r, search, mode='constant')
    V = np.empty((side * side, N), dtype=float)

    for jy in range(side):
        dy = jy - search
        sy0 = search + dy
        for ix in range(side):
            dx = ix - search
            sx0 = search + dx
            S = Cp[sy0:sy0 + n, sx0:sx0 + n]
            ss2 = nd.uniform_filter(S * S, size=ksize, mode='nearest')
            cr = nd.uniform_filter(a_r * S, size=ksize, mode='nearest')
            den = np.sqrt(np.maximum(aa2, floor) *
                          np.maximum(ss2, floor) + 1e-18)
            V[jy * side + ix] = (cr / den).ravel()

    cols = np.arange(N)
    best = np.argmax(V, axis=0)
    peak = V[best, cols]
    jy = best // side
    ix = best - jy * side

    vl = ix > 0
    vr = ix < side - 1
    vu = jy > 0
    vd = jy < side - 1

    il = V[np.where(vl, best - 1, best), cols]
    ir = V[np.where(vr, best + 1, best), cols]
    iu = V[np.where(vu, best - side, best), cols]
    idn = V[np.where(vd, best + side, best), cols]

    sx = _sub_arr(il, peak, ir)
    sy = _sub_arr(iu, peak, idn)
    sx = np.where(vl & vr, sx, 0.0)
    sy = np.where(vu & vd, sy, 0.0)

    du = (ix - search + sx).reshape(n, n)
    dv = (jy - search + sy).reshape(n, n)
    q = np.clip(peak, 0.0, 1.0).reshape(n, n)
    edge = ((ix == 0) | (ix == side - 1) |
            (jy == 0) | (jy == side - 1)).reshape(n, n)
    return du, dv, q, edge


def _detect_peaks(img):
    s = nd.gaussian_filter(img, 0.78, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-9:
        return np.zeros((0, 3), float)
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > med + 2.55 * mad)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 3), float)
    v = s - med
    cx = v[ys, xs]
    dx = _sub_arr(v[ys, xs - 1], cx, v[ys, xs + 1])
    dy = _sub_arr(v[ys - 1, xs], cx, v[ys + 1, xs])
    score = cx / mad
    return np.column_stack((ys.astype(float) + dy,
                            xs.astype(float) + dx,
                            score))


def _fit_particle_correction(px, py, du, dv, ua, va, sa, sb):
    ru = du - ua
    rv = dv - va
    dxc = px - _C
    dyc = py - _C
    rr = np.hypot(dxc, dyc)

    n32 = int(np.sum(rr <= 32.0))
    if n32 < 4:
        return 0.0, 0.0, 0.0

    sigma = float(np.clip(np.sqrt(5400.0 / max(float(n32), 1.0)), 9.0, 22.0))
    r2 = dxc * dxc + dyc * dyc
    base = np.exp(-0.5 * r2 / (sigma * sigma))
    base = np.where(rr <= min(38.0, 2.6 * sigma), base, 0.0)
    qw = np.clip(np.minimum(sa, sb) / 3.0, 0.25, 1.4)
    w0 = base * qw
    active = w0 > 0.04
    na = int(np.sum(active))
    if na < 4:
        return 0.0, 0.0, 0.0

    x = dxc[active] / sigma
    y = dyc[active] / sigma
    if na >= 12:
        J = np.column_stack((np.ones(na), x, y, x * x, x * y, y * y))
        deg = 2
    elif na >= 6:
        J = np.column_stack((np.ones(na), x, y))
        deg = 1
    else:
        J = np.ones((na, 1))
        deg = 0

    wb = w0[active]
    rua = ru[active]
    rva = rv[active]
    med = float(np.median(np.hypot(rua, rva)))
    scale = max(1.4826 * med, 0.03)
    w = wb.copy()
    cu = np.zeros(J.shape[1])
    cv = np.zeros(J.shape[1])

    for _ in range(4):
        H = J.T @ (J * w[:, None])
        tr = float(np.trace(H)) / max(1, H.shape[0]) + 1e-12
        H = H + np.eye(H.shape[0]) * (1.5e-4 * tr)
        try:
            cu = np.linalg.solve(H, J.T @ (w * rua))
            cv = np.linalg.solve(H, J.T @ (w * rva))
        except np.linalg.LinAlgError:
            cu = np.linalg.lstsq(H, J.T @ (w * rua), rcond=None)[0]
            cv = np.linalg.lstsq(H, J.T @ (w * rva), rcond=None)[0]
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            return 0.0, 0.0, 0.0
        eu = rua - J @ cu
        ev = rva - J @ cv
        rho = np.hypot(eu, ev)
        scale = max(1.4826 * float(np.median(rho)), 0.025)
        w = wb / (1.0 + (rho / (2.6 * scale)) ** 2)

    eu = rua - J @ cu
    ev = rva - J @ cv
    rho = np.hypot(eu, ev)
    sw = float(np.sum(w)) + 1e-12
    neff = sw * sw / (float(np.sum(w * w)) + 1e-12)
    rms = float(np.sqrt(np.sum(w * (eu * eu + ev * ev)) / sw))

    conf = float(np.clip((neff - 4.0) / 10.0, 0.0, 1.0))
    if rms > 0.22:
        conf *= 1.0 / (1.0 + ((rms - 0.22) / 0.38) ** 2)
    if conf < 0.03:
        return 0.0, 0.0, 0.0

    if deg == 2:
        c2 = 8.25 / (sigma * sigma)
        cu0 = float(cu[0] + (cu[3] + cu[5]) * c2)
        cv0 = float(cv[0] + (cv[3] + cv[5]) * c2)
    else:
        cu0 = float(cu[0])
        cv0 = float(cv[0])

    cu0 = float(np.clip(cu0, -0.8, 0.8))
    cv0 = float(np.clip(cv0, -0.8, 0.8))
    return cu0 * conf, cv0 * conf, conf


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    ar = A - G
    br = B - G
    ar = ar - nd.gaussian_filter(ar, 6.5, mode='nearest')
    br = br - nd.gaussian_filter(br, 6.5, mode='nearest')
    ar -= float(np.median(ar))
    br -= float(np.median(br))

    af = nd.gaussian_filter(ar, 0.45, mode='nearest')
    bf = nd.gaussian_filter(br, 0.45, mode='nearest')
    sc = float(np.sqrt(0.5 * (np.mean(af * af) + np.mean(bf * bf))))
    if not np.isfinite(sc) or sc < 1e-10:
        return 0.0, 0.0
    a = af / sc
    b = bf / sc

    pa = _detect_peaks(ar)
    pb = _detect_peaks(br)

    if pa.shape[0]:
        ra_all = np.hypot(pa[:, 1] - _C, pa[:, 0] - _C)
        na_d = int(np.sum((ra_all <= 44.0) & (pa[:, 2] > 2.65)))
    else:
        na_d = 0
    if pb.shape[0]:
        rb_all = np.hypot(pb[:, 1] - _C, pb[:, 0] - _C)
        nb_d = int(np.sum((rb_all <= 44.0) & (pb[:, 2] > 2.65)))
    else:
        nb_d = 0
    npk = 0.5 * (na_d + nb_d)

    if npk < 70.0:
        kc, km, kf = 23, 19, 17
        hc, hn = 14, 10
    elif npk < 180.0:
        kc, km, kf = 19, 15, 11
        hc, hn = 12, 9
    elif npk < 400.0:
        kc, km, kf = 15, 11, 9
        hc, hn = 10, 7
    else:
        kc, km, kf = 13, 9, 7
        hc, hn = 8, 6

    Y, X = np.mgrid[:n, :n].astype(float)
    u0, v0 = _global_shift(a, b)

    nodes5 = np.array([24.0, 44.0, 64.0, 84.0, 104.0])
    du, dv, w = _node_field(a, b, nodes5, hc, 8)
    U = _fuse_nodes(du, w, nodes5, 0.52, 0.045, u0, Y, X)
    V = _fuse_nodes(dv, w, nodes5, 0.52, 0.045, v0, Y, X)
    U = np.clip(U, -10.5, 10.5)
    V = np.clip(V, -10.5, 10.5)

    bcoef = nd.spline_filter(b, order=3, mode='nearest')
    C = nd.map_coordinates(
        bcoef, [Y + V, X + U], order=3, mode='nearest', prefilter=False
    )

    nodes7 = np.array([34.0, 44.0, 54.0, 64.0, 74.0, 84.0, 94.0])
    du, dv, w = _node_field(a, C, nodes7, hn, 3)
    dU = _fuse_nodes(du, w, nodes7, 0.56, 0.020, 0.0, Y, X)
    dV = _fuse_nodes(dv, w, nodes7, 0.56, 0.020, 0.0, Y, X)
    U = np.clip(U + np.clip(dU, -3.6, 3.6), -10.5, 10.5)
    V = np.clip(V + np.clip(dV, -3.6, 3.6), -10.5, 10.5)

    y0, y1 = 23, 105
    x0, x1 = 23, 105
    a_r = a[y0:y1, x0:x1]

    stages = (
        (2, kc, 4.2 if kc >= 19 else 3.7),
        (1, km, 3.1 if kc >= 19 else 2.7),
        (1, kf, 2.6 if kf >= 11 else 2.15),
    )

    for search, ksize, sig in stages:
        C = nd.map_coordinates(
            bcoef, [Y + V, X + U], order=3, mode='nearest', prefilter=False
        )
        C_r = C[y0:y1, x0:x1]
        dru, drv, q, edge = _dense_roi(a_r, C_r, search, ksize)
        qf = max(0.10, 1.10 / float(ksize))
        ww = np.maximum(q - qf, 0.0)
        ww = ww * ww
        ww = np.where(edge, 0.20 * ww, ww)
        ww[:6, :] = 0.0
        ww[-6:, :] = 0.0
        ww[:, :6] = 0.0
        ww[:, -6:] = 0.0

        sw = nd.gaussian_filter(ww, sig, mode='nearest')
        su = nd.gaussian_filter(ww * dru, sig, mode='nearest')
        sv = nd.gaussian_filter(ww * drv, sig, mode='nearest')
        lam = 0.004 + 0.010 * float(np.mean(ww))
        lim = float(search) + 0.62
        cu = np.clip(su / (sw + lam), -lim, lim)
        cv = np.clip(sv / (sw + lam), -lim, lim)

        U[y0:y1, x0:x1] += cu
        V[y0:y1, x0:x1] += cv
        U = np.clip(U, -10.5, 10.5)
        V = np.clip(V, -10.5, 10.5)

    if pa.shape[0] >= 4 and pb.shape[0] >= 4:
        ra = np.hypot(pa[:, 1] - _C, pa[:, 0] - _C)
        rb = np.hypot(pb[:, 1] - _C, pb[:, 0] - _C)
        selA = (ra <= 34.0) & (pa[:, 2] > 2.65)
        selB = (rb <= 52.0) & (pb[:, 2] > 2.65)
        ya_a = pa[selA, 0]; xa_a = pa[selA, 1]; sa_a = pa[selA, 2]
        yb_a = pb[selB, 0]; xb_a = pb[selB, 1]; sb_a = pb[selB, 2]

        if ya_a.size >= 4 and yb_a.size >= 4:
            ua = nd.map_coordinates(U, [ya_a, xa_a], order=1, mode='nearest')
            va = nd.map_coordinates(V, [ya_a, xa_a], order=1, mode='nearest')
            predx = xa_a + ua
            predy = ya_a + va

            d2 = ((predx[:, None] - xb_a[None, :]) ** 2 +
                  (predy[:, None] - yb_a[None, :]) ** 2)
            nb = np.argmin(d2, axis=1)
            na = np.argmin(d2, axis=0)
            idx = np.arange(ya_a.size)
            mutual = na[nb] == idx
            dist = np.sqrt(d2[idx, nb])

            if npk < 80.0:
                gate = 1.12
            elif npk < 400.0:
                gate = 0.92
            else:
                gate = 0.74

            ratio = np.abs(np.log((sb_a[nb] + 0.5) / (sa_a + 0.5)))
            good = mutual & (dist < gate) & (ratio < 0.90)
            if int(np.sum(good)) >= 6:
                gi = idx[good]
                gj = nb[good]
                ddx = xb_a[gj] - xa_a[gi]
                ddy = yb_a[gj] - ya_a[gi]
                cu, cv, conf = _fit_particle_correction(
                    xa_a[gi], ya_a[gi], ddx, ddy,
                    ua[gi], va[gi], sa_a[gi], sb_a[gj]
                )
                if conf > 0.15:
                    U = np.clip(U, -10.5, 10.5)
                    V = np.clip(V, -10.5, 10.5)
                    k0p = (n - 10) // 2
                    um = float(np.mean(U[k0p:k0p + 10, k0p:k0p + 10])) + cu
                    vm = float(np.mean(V[k0p:k0p + 10, k0p:k0p + 10])) + cv
                    return float(np.clip(um, -9.5, 9.5)), \
                           float(np.clip(vm, -9.5, 9.5))

    k0 = (n - 10) // 2
    um = float(np.mean(U[k0:k0 + 10, k0:k0 + 10]))
    vm = float(np.mean(V[k0:k0 + 10, k0:k0 + 10]))
    return float(np.clip(um, -9.5, 9.5)), float(np.clip(vm, -9.5, 9.5))
