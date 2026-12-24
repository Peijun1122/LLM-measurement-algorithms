import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

_C = 63.5


def _p3(l, m, r):
    eps = 1e-7
    ll = np.log(max(float(l), eps))
    lc = np.log(max(float(m), eps))
    lr = np.log(max(float(r), eps))
    den = 2.0 * lc - ll - lr
    if l > eps and m > eps and r > eps and den > 1e-10:
        return float(np.clip(0.5 * (lr - ll) / den, -0.5, 0.5))
    d2 = float(l) - 2.0 * float(m) + float(r)
    if d2 < -1e-10:
        return float(np.clip(0.5 * (float(l) - float(r)) / d2, -0.5, 0.5))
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
    ok2 = (~ok) & (valid & (d2 < -1e-9))
    off2 = np.where(ok2, 0.5 * (l - r) / np.where(ok2, d2, -1.0), 0.0)
    return np.clip(np.where(ok, off, off2), -0.5, 0.5)


def _count_peaks(img):
    s = nd.gaussian_filter(img, 0.6, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-10:
        return 0
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > med + 2.8 * mad)
    mask[:2, :] = False
    mask[-2:, :] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0
    rr = (ys - _C) ** 2 + (xs - _C) ** 2
    return int(np.sum(rr <= 44.0 * 44.0))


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


def _dense_fields(a, C, search, ksize):
    n = a.shape[0]
    N = n * n
    side = 2 * search + 1
    aa2 = nd.uniform_filter(a * a, size=ksize, mode='nearest')
    floor = 0.015 * float(np.mean(aa2)) + 1e-12
    Cp = np.pad(C, search, mode='constant')
    V = np.empty((side * side, N), dtype=float)

    for jy in range(side):
        dy = jy - search
        for ix in range(side):
            dx = ix - search
            S = Cp[search + dy:search + dy + n, search + dx:search + dx + n]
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

    sx = _sub_offsets(il, peak, ir, vl & vr)
    sy = _sub_offsets(iu, peak, idn, vu & vd)
    sx = np.where(vl & vr, sx, 0.0)
    sy = np.where(vu & vd, sy, 0.0)

    du = (ix - search + sx).reshape(n, n)
    dv = (jy - search + sy).reshape(n, n)
    q = np.clip(peak, 0.0, 1.0).reshape(n, n)
    edge = ((ix == 0) | (ix == side - 1) |
            (jy == 0) | (jy == side - 1)).reshape(n, n)
    return du, dv, q, edge


def _phase_grad(z):
    re = np.asarray(z.real, float)
    im = np.asarray(z.imag, float)
    dre_x = np.gradient(re, axis=1)
    dre_y = np.gradient(re, axis=0)
    dim_x = np.gradient(im, axis=1)
    dim_y = np.gradient(im, axis=0)
    amp = np.hypot(re, im)
    den = amp * amp + 1e-9
    gx = (re * dim_x - im * dre_x) / den
    gy = (re * dim_y - im * dre_y) / den
    return gx, gy, amp


def _gabor_bank(n, k0, bw, p=2.0):
    fy = 2.0 * np.pi * np.fft.fftfreq(n)[:, None]
    fx = 2.0 * np.pi * np.fft.fftfreq(n)[None, :]
    k = np.hypot(fx, fy)
    radial = np.exp(-0.5 * ((k - k0) / bw) ** 2)
    radial *= 1.0 - np.exp(-(k / (0.30 * k0)) ** 2)
    Hs = []
    for th in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
        proj = (fx * np.cos(th) + fy * np.sin(th)) / (k + 1e-12)
        ang = np.maximum(proj, 0.0) ** p
        Hs.append(radial * ang)
    return Hs


def _solve_phase(A11, A12, A22, B1, B2, limit):
    tr = A11 + A22
    eps = 0.035 * tr + 1e-10
    d11 = A11 + eps
    d22 = A22 + eps
    det = d11 * d22 - A12 * A12
    det = np.maximum(det, 1e-18)
    du = (d22 * B1 - A12 * B2) / det
    dv = (d11 * B2 - A12 * B1) / det
    return np.clip(du, -limit, limit), np.clip(dv, -limit, limit)


def _phase_scale(a, bcoef, U, V, k0, bw, sig, iterations):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    Hs = _gabor_bank(n, k0, bw)
    FA = np.fft.fft2(a)
    za_list = []
    gax_list = []
    gay_list = []
    ampa_list = []
    for H in Hs:
        za = np.fft.ifft2(FA * H)
        gx, gy, amp = _phase_grad(za)
        za_list.append(za)
        gax_list.append(gx)
        gay_list.append(gy)
        ampa_list.append(amp)

    for it in range(iterations):
        bwarp = nd.map_coordinates(
            bcoef, [Y + V, X + U], order=3, mode='nearest', prefilter=False
        )
        FB = np.fft.fft2(bwarp)
        items = []
        A11 = np.zeros((n, n), float)
        A12 = np.zeros((n, n), float)
        A22 = np.zeros((n, n), float)
        B1 = np.zeros((n, n), float)
        B2 = np.zeros((n, n), float)

        for oi, H in enumerate(Hs):
            zb = np.fft.ifft2(FB * H)
            gxb, gyb, ampb = _phase_grad(zb)
            gx = 0.5 * (gax_list[oi] + gxb)
            gy = 0.5 * (gay_list[oi] + gyb)
            gn = np.hypot(gx, gy)
            gsc = np.minimum(1.0, 2.6 / (gn + 1e-12))
            gx *= gsc
            gy *= gsc

            amp_eff = np.sqrt(ampa_list[oi] * ampb)
            rms = float(np.sqrt(np.mean(amp_eff * amp_eff))) + 1e-12
            an = amp_eff / rms
            q25 = float(np.percentile(an, 25.0))
            w = np.maximum(an - 1.45 * q25, 0.0) ** 2
            w = np.minimum(w, 9.0)

            za = za_list[oi]
            dphi = np.angle(
                (za / (ampa_list[oi] + 1e-9)) *
                np.conj(zb / (ampb + 1e-9))
            )
            items.append((gx, gy, dphi, w))
            A11 += w * gx * gx
            A12 += w * gx * gy
            A22 += w * gy * gy
            B1 += w * gx * dphi
            B2 += w * gy * dphi

        A11 = nd.gaussian_filter(A11, sig, mode='nearest')
        A12 = nd.gaussian_filter(A12, sig, mode='nearest')
        A22 = nd.gaussian_filter(A22, sig, mode='nearest')
        B1 = nd.gaussian_filter(B1, sig, mode='nearest')
        B2 = nd.gaussian_filter(B2, sig, mode='nearest')
        lim = 0.95 if it == 0 else 0.65
        du, dv = _solve_phase(A11, A12, A22, B1, B2, lim)

        A11[:] = 0.0
        A12[:] = 0.0
        A22[:] = 0.0
        B1[:] = 0.0
        B2[:] = 0.0
        for gx, gy, dphi, w in items:
            r = dphi - (gx * du + gy * dv)
            r = np.angle(np.exp(1j * r))
            fac = 1.0 / (1.0 + (r / 0.38) ** 2)
            w2 = w * fac
            A11 += w2 * gx * gx
            A12 += w2 * gx * gy
            A22 += w2 * gy * gy
            B1 += w2 * gx * dphi
            B2 += w2 * gy * dphi

        A11 = nd.gaussian_filter(A11, sig, mode='nearest')
        A12 = nd.gaussian_filter(A12, sig, mode='nearest')
        A22 = nd.gaussian_filter(A22, sig, mode='nearest')
        B1 = nd.gaussian_filter(B1, sig, mode='nearest')
        B2 = nd.gaussian_filter(B2, sig, mode='nearest')
        du, dv = _solve_phase(A11, A12, A22, B1, B2, lim)

        U = np.clip(U + du, -10.5, 10.5)
        V = np.clip(V + dv, -10.5, 10.5)

    return U, V


def _alignment_score(a, bcoef, U, V):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    C = nd.map_coordinates(
        bcoef, [Y + V, X + U], order=3, mode='nearest', prefilter=False
    )
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    w = np.exp(-r2 / (2.0 * 20.0 ** 2))
    ww = float(np.sum(w)) + 1e-12
    am = float(np.sum(w * a)) / ww
    cm = float(np.sum(w * C)) / ww
    da = a - am
    dc = C - cm
    num = float(np.sum(w * da * dc))
    den = float(np.sqrt(np.sum(w * da * da) * np.sum(w * dc * dc))) + 1e-12
    return num / den


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    a = A - G
    b = B - G
    a -= nd.gaussian_filter(a, 6.5, mode='nearest')
    b -= nd.gaussian_filter(b, 6.5, mode='nearest')
    a -= float(np.median(a))
    b -= float(np.median(b))
    a = nd.gaussian_filter(a, 0.45, mode='nearest')
    b = nd.gaussian_filter(b, 0.45, mode='nearest')

    sc = float(np.sqrt(0.5 * (np.mean(a * a) + np.mean(b * b))))
    if not np.isfinite(sc) or sc < 1e-10:
        return 0.0, 0.0
    a /= sc
    b /= sc

    npk = 0.5 * (_count_peaks(a) + _count_peaks(b))
    if npk < 110.0:
        kc, km = 21, 15
    elif npk < 300.0:
        kc, km = 17, 11
    else:
        kc, km = 13, 9

    u0, v0 = _global_shift(a, b)

    # Coarse 5 x 5 correlation field for large or spatially separated motion.
    nodes = np.linspace(24.0, 104.0, 5)
    half, srch = 14, 8
    w = 2 * half + 1
    Tu = np.zeros((5, 5), float)
    Tv = np.zeros((5, 5), float)
    Q = np.zeros((5, 5), float)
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

    Y, X = np.mgrid[:n, :n].astype(float)
    step = nodes[1] - nodes[0]
    iy = (Y - nodes[0]) / step
    ix = (X - nodes[0]) / step
    U = nd.map_coordinates(Tu_s, [iy, ix], order=1, mode='nearest')
    V = nd.map_coordinates(Tv_s, [iy, ix], order=1, mode='nearest')

    bcoef = nd.spline_filter(b, order=3, mode='nearest')
    border = np.ones((n, n), float)
    border[:6, :] = 0.0
    border[-6:, :] = 0.0
    border[:, :6] = 0.0
    border[:, -6:] = 0.0

    # Two dense normalized-correlation passes provide the phase prior.
    for search, ksize, sig in ((2, kc, 4.6), (1, km, 3.0)):
        C = nd.map_coordinates(
            bcoef, [Y + V, X + U], order=3, mode='nearest', prefilter=False
        )
        du, dv, q, edge = _dense_fields(a, C, search, ksize)
        ww = np.maximum(q - 0.10, 0.0) ** 2
        ww = np.where(edge, 0.25 * ww, ww) * border
        swr = nd.gaussian_filter(ww, sig, mode='nearest')
        sur = nd.gaussian_filter(ww * du, sig, mode='nearest')
        svr = nd.gaussian_filter(ww * dv, sig, mode='nearest')
        lam = 0.004 + 0.010 * float(np.mean(ww))
        lim = float(search) + 0.7
        U = np.clip(U + np.clip(sur / (swr + lam), -lim, lim), -10.5, 10.5)
        V = np.clip(V + np.clip(svr / (swr + lam), -lim, lim), -10.5, 10.5)

    U0 = U.copy()
    V0 = V.copy()

    # Oriented analytic-bandpass phase refinement.
    U, V = _phase_scale(a, bcoef, U, V, k0=0.80, bw=0.46, sig=2.35, iterations=2)
    U, V = _phase_scale(a, bcoef, U, V, k0=1.18, bw=0.50, sig=1.65, iterations=2)

    s0 = _alignment_score(a, bcoef, U0, V0)
    s1 = _alignment_score(a, bcoef, U, V)
    if not np.isfinite(s1) or s1 < s0 - 0.0015:
        U, V = U0, V0

    k0i = (n - 10) // 2
    um = float(np.mean(U[k0i:k0i + 10, k0i:k0i + 10]))
    vm = float(np.mean(V[k0i:k0i + 10, k0i:k0i + 10]))
    return float(np.clip(um, -9.5, 9.5)), float(np.clip(vm, -9.5, 9.5))
