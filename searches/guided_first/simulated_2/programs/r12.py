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


def _global_shift(a, b):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-(((X - _C) ** 2 + (Y - _C) ** 2) / (2.0 * 18.0 ** 2)))
    aa = a * w; bb = b * w
    aa -= aa.mean(); bb -= bb.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2
    R = 10
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1)); i = int(np.clip(i, 1, 2 * R - 1))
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
    y0 = cy - half - search; x0 = cx - half - search
    R = C[y0:y0 + w + 2 * search, x0:x0 + w + 2 * search]
    V = sliding_window_view(R, (w, w)).reshape(-1, w * w)
    V = V - V.mean(axis=1, keepdims=True)
    vn = np.sqrt(np.einsum('ij,ij->i', V, V)) + 1e-10
    S = ((V @ P.ravel()) / (pn * vn)).reshape(side, side)
    jy, ix = np.unravel_index(int(np.argmax(S)), S.shape)
    q = float(S[jy, ix])
    edge = (ix == 0) or (ix == side - 1) or (jy == 0) or (jy == side - 1)
    if not edge and ix > 0 and ix < side - 1 and jy > 0 and jy < side - 1:
        sx = _off3(S[jy, ix - 1], S[jy, ix], S[jy, ix + 1])
        sy = _off3(S[jy - 1, ix], S[jy, ix], S[jy + 1, ix])
    else:
        sx = 0.0; sy = 0.0
    return (float(ix - search + sx), float(jy - search + sy), q, edge)


def _node_field(A, C, nodes, half, search):
    m = len(nodes)
    du = np.zeros((m, m)); dv = np.zeros((m, m)); qs = np.zeros((m, m))
    ed = np.zeros((m, m), bool)
    for j, cyf in enumerate(nodes):
        cy = int(round(float(cyf)))
        for i, cxf in enumerate(nodes):
            cx = int(round(float(cxf)))
            uu, vv, qq, ee = _corr_patch(A, C, cy, cx, half, search)
            du[j, i] = uu; dv[j, i] = vv; qs[j, i] = qq; ed[j, i] = ee
    w = np.clip((qs - 0.10) / 0.45, 0.0, 1.0) ** 2
    w = np.where(ed, 0.18 * w, w)
    return du, dv, w


def _fuse_dense(vals, weights, nodes, sig, lam, prior, Y, X):
    sw = nd.gaussian_filter(weights, sig, mode='nearest')
    sv = nd.gaussian_filter(weights * vals, sig, mode='nearest')
    out = (sv + lam * prior) / (sw + lam)
    n0 = float(nodes[0]); step = float(nodes[1] - nodes[0])
    coords_y = (Y - n0) / step
    coords_x = (X - n0) / step
    return nd.map_coordinates(out, [coords_y, coords_x], order=1, mode='nearest')


def _detect_peaks(img):
    s = nd.gaussian_filter(img, 0.78, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-9:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > med + 2.55 * mad)
    mask[:4, :] = False; mask[-4:, :] = False
    mask[:, :4] = False; mask[:, -4:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    v = s - med
    dx = np.empty(ys.size); dy = np.empty(ys.size)
    for k in range(ys.size):
        y = int(ys[k]); x = int(xs[k])
        dx[k] = _off3(float(v[y, x - 1]), float(v[y, x]), float(v[y, x + 1]))
        dy[k] = _off3(float(v[y - 1, x]), float(v[y, x]), float(v[y + 1, x]))
    score = v[ys, xs] / mad
    return ys.astype(float) + dy, xs.astype(float) + dx, score


def _fit_particle_correction(px, py, du, dv, ua, va, sa, sb, score_use):
    ru = du - ua
    rv = dv - va
    dxc = px - _C; dyc = py - _C
    rr = np.hypot(dxc, dyc)

    n30 = int(np.sum(rr <= 30.0))
    if n30 < 4:
        return 0.0, 0.0, 0.0

    sigma = float(np.clip(np.sqrt(5400.0 / max(float(n30), 1.0)), 9.0, 24.0))
    r2 = dxc * dxc + dyc * dyc
    base = np.exp(-0.5 * r2 / (sigma * sigma))
    base = np.where(rr <= min(38.0, 2.5 * sigma), base, 0.0)
    qw = np.clip(np.minimum(sa, sb) / 3.0, 0.25, 1.4)
    w0 = base * qw

    active = w0 > 0.03
    na = int(np.sum(active))
    if na < 4:
        return 0.0, 0.0, 0.0

    x = dxc / sigma; y = dyc / sigma
    if na >= 12:
        J = np.column_stack((np.ones(na), x[active], y[active],
                             x[active] * x[active],
                             x[active] * y[active],
                             y[active] * y[active]))
        deg = 2
    elif na >= 6:
        J = np.column_stack((np.ones(na), x[active], y[active]))
        deg = 1
    else:
        J = np.ones((na, 1))
        deg = 0

    wb = w0[active]
    rua = ru[active]; rva = rv[active]
    med = float(np.median(np.hypot(rua, rva)))
    scale = max(1.4826 * med, 0.04)
    w = wb.copy()
    cu = np.zeros(J.shape[1]); cv = np.zeros(J.shape[1])

    for _ in range(4):
        H = J.T @ (J * w[:, None])
        tr = float(np.trace(H)) / max(1, H.shape[0]) + 1e-12
        H = H + np.eye(H.shape[0]) * (1.2e-4 * tr)
        try:
            cu = np.linalg.solve(H, J.T @ (w * rua))
            cv = np.linalg.solve(H, J.T @ (w * rva))
        except np.linalg.LinAlgError:
            cu = np.linalg.lstsq(H, J.T @ (w * rua), rcond=None)[0]
            cv = np.linalg.lstsq(H, J.T @ (w * rva), rcond=None)[0]
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            return 0.0, 0.0, 0.0
        eu = rua - J @ cu; ev = rva - J @ cv
        rho = np.hypot(eu, ev)
        scale = max(1.4826 * float(np.median(rho)), 0.03)
        w = wb / (1.0 + (rho / (2.6 * scale)) ** 2)

    eu = rua - J @ cu; ev = rva - J @ cv
    rho = np.hypot(eu, ev)
    sw = float(np.sum(w)) + 1e-12
    neff = sw * sw / (float(np.sum(w * w)) + 1e-12)
    rms = float(np.sqrt(np.sum(w * (eu * eu + ev * ev)) / sw))

    conf = float(np.clip((neff - 3.0) / 8.0, 0.0, 1.0))
    if rms > 0.40:
        conf *= 1.0 / (1.0 + ((rms - 0.40) / 0.75) ** 2)

    if deg == 2:
        c2 = 8.25 / (sigma * sigma)
        cu0 = float(cu[0] + (cu[3] + cu[5]) * c2)
        cv0 = float(cv[0] + (cv[3] + cv[5]) * c2)
    else:
        cu0 = float(cu[0]); cv0 = float(cv[0])

    cu0 = float(np.clip(cu0, -1.4, 1.4))
    cv0 = float(np.clip(cv0, -1.4, 1.4))
    return cu0 * conf, cv0 * conf, conf


def estimate(A, B, G):
    A = np.asarray(A, float); B = np.asarray(B, float); G = np.asarray(G, float)
    n = A.shape[0]

    ar = A - G
    br = B - G
    ar = ar - nd.gaussian_filter(ar, 7.0, mode='nearest')
    br = br - nd.gaussian_filter(br, 7.0, mode='nearest')
    ar -= float(np.median(ar))
    br -= float(np.median(br))

    sc = float(np.sqrt(0.5 * (np.mean(ar * ar) + np.mean(br * br))))
    if not np.isfinite(sc) or sc < 1e-10:
        return 0.0, 0.0
    a = nd.gaussian_filter(ar, 0.45, mode='nearest') / sc
    b = nd.gaussian_filter(br, 0.45, mode='nearest') / sc

    # Direct particle detections are reused both for density adaptation and matching.
    ya_all, xa_all, sa_all = _detect_peaks(ar)
    yb_all, xb_all, sb_all = _detect_peaks(br)

    if sa_all.size:
        ra_all = np.hypot(xa_all - _C, ya_all - _C)
        na_dens = int(np.sum((ra_all <= 44.0) & (sa_all > 2.8)))
    else:
        na_dens = 0
    if sb_all.size:
        rb_all = np.hypot(xb_all - _C, yb_all - _C)
        nb_dens = int(np.sum((rb_all <= 44.0) & (sb_all > 2.8)))
    else:
        nb_dens = 0
    npk = 0.5 * (na_dens + nb_dens)

    if npk < 65.0:
        h_fin = 6
    elif npk < 170.0:
        h_fin = 5
    elif npk < 360.0:
        h_fin = 4
    else:
        h_fin = 3

    Y, X = np.mgrid[:n, :n].astype(float)
    u0, v0 = _global_shift(a, b)

    # Coarse nodal field: direct absolute displacement, search covers full range.
    nodes0 = np.array([20.0, 42.0, 64.0, 86.0, 108.0])
    du, dv, w = _node_field(a, b, nodes0, 10, 8)
    U = _fuse_dense(du, w, nodes0, 0.55, 0.012, u0, Y, X)
    V = _fuse_dense(dv, w, nodes0, 0.55, 0.012, v0, Y, X)
    U = np.clip(U, -10.5, 10.5); V = np.clip(V, -10.5, 10.5)

    bcoef = nd.spline_filter(b, order=3, mode='nearest')

    # Successive sparse nodal refinements against the deformed second frame.
    stages = (
        (np.array([28.0, 40.0, 52.0, 64.0, 76.0, 88.0, 100.0]), 7, 3, 0.65),
        (np.array([36.0, 43.0, 50.0, 57.0, 64.0, 71.0, 78.0, 85.0, 92.0]), 5, 2, 0.58),
        (np.array([48.0, 52.0, 56.0, 60.0, 64.0, 68.0, 72.0, 76.0, 80.0]), h_fin, 1, 0.62),
    )

    for nodes, half, search, ssig in stages:
        C = nd.map_coordinates(
            bcoef, [Y + V, X + U], order=3, mode='nearest', prefilter=False
        )
        du, dv, w = _node_field(a, C, nodes, half, search)
        lam = 0.010 if search > 1 else 0.014
        dU = _fuse_dense(du, w, nodes, ssig, lam, 0.0, Y, X)
        dV = _fuse_dense(dv, w, nodes, ssig, lam, 0.0, Y, X)
        lim = float(search) + 0.7
        U = np.clip(U + np.clip(dU, -lim, lim), -10.5, 10.5)
        V = np.clip(V + np.clip(dV, -lim, lim), -10.5, 10.5)

    k0 = (n - 10) // 2
    um = float(np.mean(U[k0:k0 + 10, k0:k0 + 10]))
    vm = float(np.mean(V[k0:k0 + 10, k0:k0 + 10]))

    # Particle correspondence correction around the centre.
    corr_u = 0.0; corr_v = 0.0
    if ya_all.size and yb_all.size:
        ra = np.hypot(xa_all - _C, ya_all - _C)
        rb = np.hypot(xb_all - _C, yb_all - _C)
        selA = ra <= 35.0
        selB = rb <= 50.0
        ya = ya_all[selA]; xa = xa_all[selA]; sa = sa_all[selA]
        yb = yb_all[selB]; xb = xb_all[selB]; sb = sb_all[selB]

        if ya.size >= 3 and yb.size >= 3:
            ua = nd.map_coordinates(U, [ya, xa], order=1, mode='nearest')
            va = nd.map_coordinates(V, [ya, xa], order=1, mode='nearest')
            predx = xa + ua; predy = ya + va

            d2 = ((predx[:, None] - xb[None, :]) ** 2 +
                  (predy[:, None] - yb[None, :]) ** 2)
            near_b = np.argmin(d2, axis=1)
            near_a = np.argmin(d2, axis=0)
            idx = np.arange(ya.size)
            mutual = near_a[near_b] == idx
            dist = np.sqrt(d2[idx, near_b])

            if npk > 500.0:
                gate = 0.88
            elif npk > 260.0:
                gate = 1.05
            else:
                gate = 1.32

            ratio = np.abs(np.log(
                (sb[near_b] + 0.5) / (sa + 0.5)
            ))
            good = mutual & (dist < gate) & (ratio < 1.0)
            if int(np.sum(good)) >= 4:
                gi = idx[good]
                gj = near_b[good]
                ddx = xb[gj] - xa[gi]
                ddy = yb[gj] - ya[gi]
                cu, cv, conf = _fit_particle_correction(
                    xa[gi], ya[gi], ddx, ddy,
                    ua[gi], va[gi], sa[gi], sb[gj], 0.0
                )
                corr_u = cu; corr_v = cv

    um = float(np.clip(um + corr_u, -9.5, 9.5))
    vm = float(np.clip(vm + corr_v, -9.5, 9.5))
    return um, vm
