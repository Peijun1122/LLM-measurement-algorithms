import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

_C = 63.5


def _p3(l, m, r):
    l = float(l); m = float(m); r = float(r)
    eps = 1e-7
    ll = np.log(max(l, eps)); lc = np.log(max(m, eps)); lr = np.log(max(r, eps))
    den = 2.0 * lc - ll - lr
    if l > eps and m > eps and r > eps and den > 1e-10:
        return float(np.clip(0.5 * (lr - ll) / den, -0.5, 0.5))
    d2 = l - 2.0 * m + r
    if d2 < -1e-10:
        return float(np.clip(0.5 * (l - r) / d2, -0.5, 0.5))
    return 0.0


def _sub_arr(l, c, r, valid):
    l = np.asarray(l, float); c = np.asarray(c, float); r = np.asarray(r, float)
    eps = 1e-7
    ll = np.log(np.maximum(l, eps))
    lc = np.log(np.maximum(c, eps))
    lr = np.log(np.maximum(r, eps))
    den = 2.0 * lc - ll - lr
    ok = valid & (l > eps) & (c > eps) & (r > eps) & (den > 1e-9)
    off = np.where(ok, 0.5 * (lr - ll) / np.where(ok, den, 1.0), 0.0)
    d2 = l - 2.0 * c + r
    ok2 = (~ok) & valid & (d2 < -1e-9)
    off2 = np.where(ok2, 0.5 * (l - r) / np.where(ok2, d2, -1.0), 0.0)
    return np.clip(np.where(ok, off, off2), -0.5, 0.5)


def _global_shift(a, b):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    w = np.exp(-r2 / (2.0 * 18.0 ** 2))
    aa = a * w; bb = b * w
    aa -= aa.mean(); bb -= bb.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2; R = 10
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1)); i = int(np.clip(i, 1, 2 * R - 1))
    py, px = c0 - R + j, c0 - R + i
    sx = _p3(C[py, px - 1], C[py, px], C[py, px + 1])
    sy = _p3(C[py - 1, px], C[py, px], C[py + 1, px])
    return float(px - c0 + sx), float(py - c0 + sy)


def _corr_patch(A, C, cy, cx, half, search):
    n = A.shape[0]
    cy = int(np.clip(cy, half + search, n - 1 - half - search))
    cx = int(np.clip(cx, half + search, n - 1 - half - search))
    w = 2 * half + 1
    side = 2 * search + 1
    P = A[cy - half:cy + half + 1, cx - half:cx + half + 1]
    P = P - P.mean()
    pn = float(np.sqrt(np.sum(P * P))) + 1e-12
    y0 = cy - half - search
    x0 = cx - half - search
    R = C[y0:y0 + w + 2 * search, x0:x0 + w + 2 * search]
    V = sliding_window_view(R, (w, w)).reshape(-1, w * w)
    V = V - V.mean(axis=1, keepdims=True)
    vn = np.sqrt(np.einsum('ij,ij->i', V, V)) + 1e-12
    S = ((V @ P.ravel()) / (pn * vn)).reshape(side, side)
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    q = float(S[j, i])
    edge = (i == 0) or (i == side - 1) or (j == 0) or (j == side - 1)
    if not edge:
        sx = _p3(S[j, i - 1], q, S[j, i + 1])
        sy = _p3(S[j - 1, i], q, S[j + 1, i])
    else:
        sx = 0.0; sy = 0.0
    return float(i - search + sx), float(j - search + sy), q, edge


def _node_field(A, C, nodes, half, search):
    m = len(nodes)
    du = np.zeros((m, m)); dv = np.zeros((m, m))
    qs = np.zeros((m, m)); ed = np.zeros((m, m), bool)
    for j, cyf in enumerate(nodes):
        cy = int(round(float(cyf)))
        for i, cxf in enumerate(nodes):
            cx = int(round(float(cxf)))
            uu, vv, qq, ee = _corr_patch(A, C, cy, cx, half, search)
            du[j, i] = uu; dv[j, i] = vv; qs[j, i] = qq; ed[j, i] = ee
    return du, dv, qs, ed


def _fuse_nodes(vals, weights, nodes, sig, lam, prior, Y, X):
    sw = nd.gaussian_filter(weights, sig, mode='nearest')
    sv = nd.gaussian_filter(weights * vals, sig, mode='nearest')
    out = (sv + lam * prior) / (sw + lam)
    frac = sw / (sw + lam)
    n0 = float(nodes[0]); step = float(nodes[1] - nodes[0])
    iy = (Y - n0) / step; ix = (X - n0) / step
    field = nd.map_coordinates(out, [iy, ix], order=1, mode='nearest')
    conf = nd.map_coordinates(frac, [iy, ix], order=1, mode='nearest')
    return field, conf


def _dense_fields(a, C, search, ksize):
    n = a.shape[0]; N = n * n
    side = 2 * search + 1
    ma = nd.uniform_filter(a, size=ksize, mode='nearest')
    aa2 = nd.uniform_filter(a * a, size=ksize, mode='nearest')
    va = aa2 - ma * ma
    floor = 0.012 * float(np.mean(np.maximum(va, 0.0))) + 1e-12
    vaf = np.maximum(va, floor)

    Cp = np.pad(C, search, mode='constant')
    V = np.empty((side * side, N), dtype=float)
    for jy in range(side):
        dy = jy - search
        sy0 = search + dy
        for ix in range(side):
            dx = ix - search
            sx0 = search + dx
            S = Cp[sy0:sy0 + n, sx0:sx0 + n]
            ms = nd.uniform_filter(S, size=ksize, mode='nearest')
            ss2 = nd.uniform_filter(S * S, size=ksize, mode='nearest')
            cov = nd.uniform_filter(a * S, size=ksize, mode='nearest') - ma * ms
            vs = np.maximum(ss2 - ms * ms, floor)
            den = np.sqrt(vaf * vs + 1e-18)
            V[jy * side + ix] = (cov / den).ravel()

    cols = np.arange(N)
    best = np.argmax(V, axis=0)
    peak = V[best, cols]
    jy = best // side
    ix = best - jy * side

    vl = ix > 0; vr = ix < side - 1
    vu = jy > 0; vd = jy < side - 1
    il = V[np.where(vl, best - 1, best), cols]
    ir = V[np.where(vr, best + 1, best), cols]
    iu = V[np.where(vu, best - side, best), cols]
    idn = V[np.where(vd, best + side, best), cols]

    sx = _sub_arr(il, peak, ir, vl & vr)
    sy = _sub_arr(iu, peak, idn, vu & vd)
    sx = np.where(vl & vr, sx, 0.0)
    sy = np.where(vu & vd, sy, 0.0)

    du = (ix - search + sx).reshape(n, n)
    dv = (jy - search + sy).reshape(n, n)
    q = np.clip(peak, 0.0, 1.0).reshape(n, n)
    edge = ((ix == 0) | (ix == side - 1) |
            (jy == 0) | (jy == side - 1)).reshape(n, n)
    return du, dv, q, edge


def _count_peaks(img):
    s = nd.gaussian_filter(img, 0.6, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-10:
        return 0
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > med + 2.90 * mad)
    mask[:3, :] = False; mask[-3:, :] = False
    mask[:, :3] = False; mask[:, -3:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0
    rr = (ys - _C) ** 2 + (xs - _C) ** 2
    return int(np.sum(rr <= 44.0 * 44.0))


def estimate(A, B, G):
    A = np.asarray(A, float); B = np.asarray(B, float); G = np.asarray(G, float)
    n = A.shape[0]

    a = A - G
    b = B - G
    a -= nd.gaussian_filter(a, 6.0, mode='nearest')
    b -= nd.gaussian_filter(b, 6.0, mode='nearest')
    a -= float(np.median(a)); b -= float(np.median(b))
    a = nd.gaussian_filter(a, 0.45, mode='nearest')
    b = nd.gaussian_filter(b, 0.45, mode='nearest')

    sc = float(np.sqrt(0.5 * (np.mean(a * a) + np.mean(b * b))))
    if not np.isfinite(sc) or sc < 1e-10:
        return 0.0, 0.0
    a /= sc; b /= sc

    npk = 0.5 * (_count_peaks(a) + _count_peaks(b))
    if npk < 70.0:
        kc, km, kf, ks = 23, 19, 15, 11
    elif npk < 180.0:
        kc, km, kf, ks = 19, 15, 11, 9
    elif npk < 400.0:
        kc, km, kf, ks = 15, 11, 9, 7
    else:
        kc, km, kf, ks = 13, 9, 7, 7

    Y, X = np.mgrid[:n, :n].astype(float)
    u0, v0 = _global_shift(a, b)

    # Wide prior: stable on sparse frames, but can blend opposite streams.
    nw = np.linspace(22.0, 105.0, 5)
    wdu, wdv, wq, wed = _node_field(a, b, nw, 14, 8)
    wwq = np.maximum(wq - 0.035, 0.0) ** 2
    wwq = np.where(wed, 0.18 * wwq, wwq)
    Uw, Cw = _fuse_nodes(wdu, wwq, nw, 0.45, 0.030, u0, Y, X)
    Vw, _ = _fuse_nodes(wdv, wwq, nw, 0.45, 0.030, v0, Y, X)

    # Fine prior: localizes the two sides of a shear layer or vortex.
    nf = np.linspace(18.0, 108.0, 7)
    fdu, fdv, fq, fed = _node_field(a, b, nf, 9, 8)
    fwq = np.maximum(fq - 0.10, 0.0) ** 2
    fwq = np.where(fed, 0.14 * fwq, fwq)
    Uf, Cf = _fuse_nodes(fdu, fwq, nf, 0.50, 0.055, u0, Y, X)
    Vf, _ = _fuse_nodes(fdv, fwq, nf, 0.50, 0.055, v0, Y, X)

    wf = Cf * Cf + 1e-8
    ww = Cw * Cw + 1e-8
    U = np.clip((wf * Uf + ww * Uw) / (wf + ww), -10.5, 10.5)
    V = np.clip((wf * Vf + ww * Vw) / (wf + ww), -10.5, 10.5)

    bcoef = nd.spline_filter(b, order=3, mode='nearest')

    # Dense zero-mean normalized-correlation refinement on a central ROI.
    r0, r1 = 26, 102
    a_r = a[r0:r1, r0:r1]
    Yr = Y[r0:r1, r0:r1]; Xr = X[r0:r1, r0:r1]
    border = 8

    if npk < 70.0:
        stages = ((3, kc, 6.8), (2, km, 5.2), (1, km, 4.0),
                  (1, kf, 3.2), (1, ks, 2.7))
    elif npk < 180.0:
        stages = ((3, kc, 6.0), (2, km, 4.6), (1, km, 3.5),
                  (1, kf, 2.8), (1, ks, 2.3))
    else:
        stages = ((3, kc, 5.2), (2, km, 4.0), (1, km, 3.1),
                  (1, kf, 2.5), (1, ks, 2.0))

    for search, ksize, sig in stages:
        Cr = nd.map_coordinates(
            bcoef, [Yr + V[r0:r1, r0:r1], Xr + U[r0:r1, r0:r1]],
            order=3, mode='nearest', prefilter=False
        )
        du, dv, q, edge = _dense_fields(a_r, Cr, search, ksize)

        qf = max(0.085, 1.05 / float(ksize))
        wwq2 = np.maximum(q - qf, 0.0)
        wwq2 = wwq2 * wwq2
        wwq2 = np.where(edge, 0.22 * wwq2, wwq2)
        wwq2[:border, :] = 0.0; wwq2[-border:, :] = 0.0
        wwq2[:, :border] = 0.0; wwq2[:, -border:] = 0.0

        core = wwq2[border:-border, border:-border]
        lam = 0.0035 + 0.0090 * float(np.mean(core))
        sw = nd.gaussian_filter(wwq2, sig, mode='nearest')
        su = nd.gaussian_filter(wwq2 * du, sig, mode='nearest')
        sv = nd.gaussian_filter(wwq2 * dv, sig, mode='nearest')

        lim = float(search) + 0.68
        du_s = np.clip(su / (sw + lam), -lim, lim)
        dv_s = np.clip(sv / (sw + lam), -lim, lim)

        U[r0:r1, r0:r1] = np.clip(U[r0:r1, r0:r1] + du_s, -10.5, 10.5)
        V[r0:r1, r0:r1] = np.clip(V[r0:r1, r0:r1] + dv_s, -10.5, 10.5)

    k0 = (n - 10) // 2
    um = float(np.mean(U[k0:k0 + 10, k0:k0 + 10]))
    vm = float(np.mean(V[k0:k0 + 10, k0:k0 + 10]))
    return float(np.clip(um, -9.5, 9.5)), float(np.clip(vm, -9.5, 9.5))
