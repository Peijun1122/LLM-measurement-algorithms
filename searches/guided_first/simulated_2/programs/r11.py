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


def _sub_offsets(l, c, r, valid):
    l = np.asarray(l, float)
    c = np.asarray(c, float)
    r = np.asarray(r, float)
    eps = 1e-7
    ll = np.log(np.maximum(l, eps))
    lc = np.log(np.maximum(c, eps))
    lr = np.log(np.maximum(r, eps))
    den = 2.0 * lc - ll - lr
    ok = valid & (l > eps) & (c > eps) & (r > eps) & (den > 1e-9)
    off = np.where(ok, 0.5 * (lr - ll) / np.where(ok, den, 1.0), 0.0)

    d2 = l - 2.0 * c + r
    ok2 = valid & (~ok) & (d2 < -1e-9)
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
    py = c0 - R + j
    px = c0 - R + i
    sx = _p3(C[py, px - 1], C[py, px], C[py, px + 1])
    sy = _p3(C[py - 1, px], C[py, px], C[py + 1, px])
    return float(px - c0 + sx), float(py - c0 + sy)


def _patch_shift(P, R, half, m):
    w = 2 * half + 1
    pp = P - P.mean()
    sp = float(np.sqrt(np.sum(pp * pp))) + 1e-12
    V = sliding_window_view(R, (w, w)).reshape(-1, w * w)
    V = V - V.mean(axis=1, keepdims=True)
    sv = np.sqrt(np.einsum('ij,ij->i', V, V)) + 1e-12
    S = ((V @ pp.ravel()) / (sp * sv)).reshape(2 * m + 1, 2 * m + 1)
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    q = float(S[j, i])
    sx = _p3(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < 2 * m else 0.0
    sy = _p3(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < 2 * m else 0.0
    return float(i - m + sx), float(j - m + sy), q


def _count_peaks(img):
    s = nd.gaussian_filter(img, 0.6, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-10:
        return 0
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > med + 2.9 * mad)
    mask[:2, :] = False
    mask[-2:, :] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0
    rr = (ys - _C) ** 2 + (xs - _C) ** 2
    return int(np.sum(rr <= 44.0 * 44.0))


def _dense_fields(a, C, search, ksize):
    n = a.shape[0]
    N = n * n
    side = 2 * search + 1
    aa2 = nd.uniform_filter(a * a, size=ksize, mode='nearest')
    floor = 0.015 * float(np.mean(aa2)) + 1e-12

    pad = search
    Cp = np.pad(C, pad, mode='constant')
    V = np.empty((side * side, N), dtype=float)
    for jy in range(side):
        dy = jy - search
        for ix in range(side):
            dx = ix - search
            S = Cp[pad + dy:pad + dy + n, pad + dx:pad + dx + n]
            ss2 = nd.uniform_filter(S * S, size=ksize, mode='nearest')
            cr = nd.uniform_filter(a * S, size=ksize, mode='nearest')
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

    sx = _sub_offsets(il, peak, ir, vl | vr)
    sy = _sub_offsets(iu, peak, idn, vu | vd)
    sx = np.where(vl & vr, sx, 0.0)
    sy = np.where(vu & vd, sy, 0.0)

    du = (ix - search + sx).reshape(n, n)
    dv = (jy - search + sy).reshape(n, n)
    q = np.clip(peak, 0.0, 1.0).reshape(n, n)
    edge = ((ix == 0) | (ix == side - 1) |
            (jy == 0) | (jy == side - 1)).reshape(n, n)
    return du, dv, q, edge


def _dense_init(a, b, npk, Y, X):
    n = a.shape[0]
    if npk < 110.0:
        kc, km, kf = 23, 19, 17
    elif npk < 300.0:
        kc, km, kf = 19, 15, 11
    else:
        kc, km, kf = 15, 11, 9

    u0, v0 = _global_shift(a, b)

    nodes = np.linspace(24.0, 104.0, 5)
    half, srch = 14, 8
    w = 2 * half + 1
    Tu = np.zeros((5, 5), dtype=float)
    Tv = np.zeros((5, 5), dtype=float)
    Q = np.zeros((5, 5), dtype=float)

    for j, cyf in enumerate(nodes):
        cy = int(cyf)
        y0 = cy - half
        for i, cxf in enumerate(nodes):
            cx = int(cxf)
            x0 = cx - half
            P = a[y0:y0 + w, x0:x0 + w]
            R = b[y0 - srch:y0 + w + srch, x0 - srch:x0 + w + srch]
            uu, vv, qq = _patch_shift(P, R, half, srch)
            Tu[j, i] = uu
            Tv[j, i] = vv
            Q[j, i] = qq

    wq = np.maximum(Q - 0.04, 0.0) ** 2
    sw = nd.gaussian_filter(wq, 0.45, mode='nearest')
    beta = 0.08
    Tu_s = (nd.gaussian_filter(Tu * wq, 0.45, mode='nearest') +
            beta * u0) / (sw + beta)
    Tv_s = (nd.gaussian_filter(Tv * wq, 0.45, mode='nearest') +
            beta * v0) / (sw + beta)

    step = nodes[1] - nodes[0]
    iy = (Y - nodes[0]) / step
    ix = (X - nodes[0]) / step
    U = nd.map_coordinates(Tu_s, [iy, ix], order=1, mode='nearest')
    V = nd.map_coordinates(Tv_s, [iy, ix], order=1, mode='nearest')

    bcoef = nd.spline_filter(b, order=3, mode='nearest')
    border = np.ones((n, n), dtype=float)
    border[:7, :] = 0.0
    border[-7:, :] = 0.0
    border[:, :7] = 0.0
    border[:, -7:] = 0.0

    stages = (
        (3, kc, 7.0),
        (2, km, 5.0),
        (1, km, 4.0),
        (1, kf, 3.0),
        (1, kf, 2.4),
    )

    for search, ksize, sig in stages:
        C = nd.map_coordinates(
            bcoef, [Y + V, X + U],
            order=3, mode='nearest', prefilter=False
        )
        du, dv, q, edge = _dense_fields(a, C, search, ksize)

        ww = np.maximum(q - 0.10, 0.0)
        ww = ww * ww
        ww = np.where(edge, 0.25 * ww, ww)
        ww *= border

        swr = nd.gaussian_filter(ww, sig, mode='nearest')
        sur = nd.gaussian_filter(ww * du, sig, mode='nearest')
        svr = nd.gaussian_filter(ww * dv, sig, mode='nearest')

        lam = 0.004 + 0.010 * float(np.mean(ww))
        du_s = sur / (swr + lam)
        dv_s = svr / (swr + lam)

        lim = float(search) + 0.7
        du_s = np.clip(du_s, -lim, lim)
        dv_s = np.clip(dv_s, -lim, lim)

        U = np.clip(U + du_s, -10.5, 10.5)
        V = np.clip(V + dv_s, -10.5, 10.5)

    return U, V


def _lk_refine(a0, b0, U, V, npk, Y, X):
    n = a0.shape[0]

    rho = max(float(npk), 1.0) / (np.pi * 44.0 * 44.0)
    sig_d = float(np.clip(np.sqrt(10.5 / (2.0 * np.pi * rho)), 3.8, 10.5))

    stages = (
        (0.95, float(np.clip(1.55 * sig_d, 8.0, 14.0)), 4, 2.8, 1.60, 0.75),
        (0.45, float(np.clip(1.20 * sig_d, 6.5, 12.0)), 4, 2.3, 1.00, 0.55),
        (0.00, sig_d,                                  4, 1.9, 0.70, 0.42),
    )

    U = U.copy()
    V = V.copy()

    for blur_add, sig, iters, c_scale, lim, post_smooth in stages:
        if blur_add > 0.0:
            af = nd.gaussian_filter(a0, blur_add, mode='nearest')
            bf = nd.gaussian_filter(b0, blur_add, mode='nearest')
        else:
            af = a0
            bf = b0

        sc = float(np.sqrt(0.5 * (np.mean(af * af) + np.mean(bf * bf)))) + 1e-12
        if not np.isfinite(sc) or sc < 1e-9:
            break
        af = af / sc
        bf = bf / sc

        bcoef = nd.spline_filter(bf, order=3, mode='nearest')
        ay, ax = np.gradient(af)

        for _ in range(iters):
            xx = X + U
            yy = Y + V
            bw = nd.map_coordinates(
                bcoef, [yy, xx], order=3, mode='nearest', prefilter=False
            )
            by, bx = np.gradient(bw)

            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - af

            ins = ((xx > 1.5) & (xx < n - 2.5) &
                   (yy > 1.5) & (yy < n - 2.5))
            if np.count_nonzero(ins) < 200:
                break

            vals = np.abs(r[ins])
            mad = float(np.median(vals)) * 1.4826
            c = max(c_scale * mad, 0.05)

            # Cauchy robust weight: downweights lost/entered particles and
            # residual background while retaining matched tracer gradients.
            w = ins.astype(float) / (1.0 + (r / c) ** 2)

            gcap = np.hypot(gx, gy)
            cap = np.minimum(1.0, 3.0 / (gcap + 1e-12))
            gx = gx * cap
            gy = gy * cap

            S = np.empty((5, n, n), dtype=float)
            S[0] = w * gx * gx
            S[1] = w * gx * gy
            S[2] = w * gy * gy
            S[3] = w * gx * r
            S[4] = w * gy * r
            S = nd.gaussian_filter(S, sigma=(0.0, sig, sig),
                                   mode='nearest', truncate=3.0)

            A11, A12, A22, B1, B2 = S
            tr = A11 + A22
            floor = 1e-6 + 0.0025 * float(np.percentile(tr, 92.0))
            eps = 0.07 * tr + floor

            d11 = A11 + eps
            d22 = A22 + eps
            det = np.maximum(d11 * d22 - A12 * A12, 1e-20)

            du = -(d22 * B1 - A12 * B2) / det
            dv = -(d11 * B2 - A12 * B1) / det

            du = np.clip(du, -lim, lim)
            dv = np.clip(dv, -lim, lim)

            if not (np.all(np.isfinite(du)) and np.all(np.isfinite(dv))):
                break

            U = np.clip(U + du, -10.5, 10.5)
            V = np.clip(V + dv, -10.5, 10.5)

            if max(float(np.max(np.abs(du))),
                   float(np.max(np.abs(dv)))) < 2e-3:
                break

        if post_smooth > 0.0:
            U = nd.gaussian_filter(U, post_smooth, mode='nearest')
            V = nd.gaussian_filter(V, post_smooth, mode='nearest')

    return np.clip(U, -10.5, 10.5), np.clip(V, -10.5, 10.5)


def _alignment_score(a, bcoef, U, V, Y, X):
    bwc = nd.map_coordinates(
        bcoef, [Y + V, X + U], order=3, mode='nearest', prefilter=False
    )
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    w = np.exp(-r2 / (2.0 * 18.0 ** 2))
    ww = float(np.sum(w)) + 1e-12
    am = float(np.sum(w * a)) / ww
    bm = float(np.sum(w * bwc)) / ww
    da = a - am
    db = bwc - bm
    num = float(np.sum(w * da * db))
    den = float(np.sqrt(np.sum(w * da * da) *
                        np.sum(w * db * db))) + 1e-12
    return num / den


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    a = A - G
    b = B - G
    a = a - nd.gaussian_filter(a, 6.0, mode='nearest')
    b = b - nd.gaussian_filter(b, 6.0, mode='nearest')
    a -= float(np.median(a))
    b -= float(np.median(b))
    a = nd.gaussian_filter(a, 0.45, mode='nearest')
    b = nd.gaussian_filter(b, 0.45, mode='nearest')

    sc = float(np.sqrt(0.5 * (np.mean(a * a) + np.mean(b * b))))
    if not np.isfinite(sc) or sc < 1e-10:
        return 0.0, 0.0
    a /= sc
    b /= sc

    Y, X = np.mgrid[:n, :n].astype(float)
    npk = 0.5 * (_count_peaks(a) + _count_peaks(b))

    U0, V0 = _dense_init(a, b, npk, Y, X)
    U1, V1 = _lk_refine(a, b, U0, V0, npk, Y, X)

    bcoef = nd.spline_filter(b, order=3, mode='nearest')
    s0 = _alignment_score(a, bcoef, U0, V0, Y, X)
    s1 = _alignment_score(a, bcoef, U1, V1, Y, X)

    if (not np.isfinite(s1)) or (s1 < s0 - 0.0010):
        U, V = U0, V0
    else:
        U, V = U1, V1

    k0 = (n - 10) // 2
    um = float(np.mean(U[k0:k0 + 10, k0:k0 + 10]))
    vm = float(np.mean(V[k0:k0 + 10, k0:k0 + 10]))
    return float(np.clip(um, -9.5, 9.5)), float(np.clip(vm, -9.5, 9.5))
