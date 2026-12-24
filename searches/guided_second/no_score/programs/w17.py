import numpy as np
from scipy import ndimage as nd


def _make_taper(w):
    t = np.ones(w, dtype=float)
    L = max(2, int(round(0.09 * w)))
    L = min(L, max(2, w // 3))
    if L > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(L) / float(L - 1)))
        t[:L] = ramp
        t[-L:] = ramp[::-1]
    return np.outer(t, t)


def _subpix(l, m, r):
    if not np.isfinite(m) or m <= 0.0:
        return 0.0
    d = 0.0
    if l > 0.0 and r > 0.0:
        ll, lm, lr = np.log(l), np.log(m), np.log(r)
        den = 2.0 * lm - ll - lr
        if den > 1e-9:
            d = 0.5 * (lr - ll) / den
        else:
            den2 = l - 2.0 * m + r
            if abs(den2) > 1e-12:
                d = 0.5 * (l - r) / den2
    else:
        den2 = l - 2.0 * m + r
        if abs(den2) > 1e-12:
            d = 0.5 * (l - r) / den2
    if not np.isfinite(d):
        return 0.0
    return float(np.clip(d, -0.5, 0.5))


def _peak(P, Q, taper, R, N):
    tw = taper.sum()
    wp = P * taper
    wq = Q * taper
    mu = wp.sum() / tw
    mv = wq.sum() / tw
    Pt = (P - mu) * taper
    Qt = (Q - mv) * taper
    ep = float(np.sum(Pt * Pt))
    eq = float(np.sum(Qt * Qt))
    if ep <= 1e-20 or eq <= 1e-20:
        return 0.0, 0.0, 0.0

    Fp = np.fft.rfft2(Pt, s=(N, N))
    Fq = np.fft.rfft2(Qt, s=(N, N))
    C = np.fft.irfft2(np.conj(Fp) * Fq, s=(N, N))

    idx = np.arange(-R, R + 1) % N
    S = C[np.ix_(idx, idx)]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    m = float(S[iy, ix])
    if not np.isfinite(m) or m <= 0.0:
        return 0.0, 0.0, 0.0

    sx = 0.0
    if 0 < ix < 2 * R:
        sx = _subpix(float(S[iy, ix - 1]), m, float(S[iy, ix + 1]))
    sy = 0.0
    if 0 < iy < 2 * R:
        sy = _subpix(float(S[iy - 1, ix]), m, float(S[iy + 1, ix]))

    q = m / (np.sqrt(ep * eq) + 1e-30)
    return float(ix - R + sx), float(iy - R + sy), float(max(q, 0.0))


def _grid_corr(a, bw, gx, gy, w, R, N, taper):
    ny, nx = len(gy), len(gx)
    rx = np.zeros((ny, nx), dtype=float)
    ry = np.zeros((ny, nx), dtype=float)
    qq = np.zeros((ny, nx), dtype=float)
    n = a.shape[0]
    for j, cy in enumerate(gy):
        y0 = int(round(cy - w / 2.0 + 0.5))
        y0 = max(0, min(n - w, y0))
        for i, cx in enumerate(gx):
            x0 = int(round(cx - w / 2.0 + 0.5))
            x0 = max(0, min(n - w, x0))
            dx, dy, q = _peak(
                a[y0:y0 + w, x0:x0 + w],
                bw[y0:y0 + w, x0:x0 + w],
                taper, R, N
            )
            rx[j, i] = dx
            ry[j, i] = dy
            qq[j, i] = q
    return rx, ry, qq


def _smooth_grid(U, V, Q, prior_u, prior_v, sigma):
    valid = (
        np.isfinite(U) & np.isfinite(V) & np.isfinite(Q) &
        (Q > 0.06) & ((U * U + V * V) < 9.5 ** 2)
    )
    if valid.sum() >= 4:
        Um = np.where(valid, U, prior_u)
        Vm = np.where(valid, V, prior_v)
        med_u = nd.median_filter(Um, size=3, mode='nearest')
        med_v = nd.median_filter(Vm, size=3, mode='nearest')
        dev = np.hypot(U - med_u, V - med_v)
        valid &= (dev <= 6.0)

    wgt = np.where(valid, np.clip(Q, 0.0, 1.0) ** 2, 0.0)
    if float(wgt.sum()) <= 1e-12:
        return prior_u.copy(), prior_v.copy()

    nu = nd.gaussian_filter(np.where(valid, U * wgt, 0.0), sigma=sigma, mode='nearest')
    nv = nd.gaussian_filter(np.where(valid, V * wgt, 0.0), sigma=sigma, mode='nearest')
    den = nd.gaussian_filter(wgt, sigma=sigma, mode='nearest')
    gu = np.where(den > 1e-7, nu / np.maximum(den, 1e-12), prior_u)
    gv = np.where(den > 1e-7, nv / np.maximum(den, 1e-12), prior_v)
    return gu, gv


def _field_to_full(gu, gv, gx, gy, X, Y):
    ix = (X - gx[0]) / (gx[1] - gx[0])
    iy = (Y - gy[0]) / (gy[1] - gy[0])
    du = nd.map_coordinates(gu, [iy, ix], order=1, mode='nearest')
    dv = nd.map_coordinates(gv, [iy, ix], order=1, mode='nearest')
    return du, dv


def _warp(bcoef, Du, Dv, X, Y):
    return nd.map_coordinates(
        bcoef, [Y + Dv, X + Du],
        order=3, mode='nearest', prefilter=False
    )


def _do_pass(a, bcoef, Du, Dv, gx, gy, w, R, N, taper, sigma, X, Y):
    bw = _warp(bcoef, Du, Dv, X, Y)
    rx, ry, qq = _grid_corr(a, bw, gx, gy, w, R, N, taper)

    GX, GY = np.meshgrid(gx, gy)
    cu = nd.map_coordinates(Du, [GY, GX], order=1, mode='nearest')
    cv = nd.map_coordinates(Dv, [GY, GX], order=1, mode='nearest')

    U = cu + rx
    V = cv + ry
    gu, gv = _smooth_grid(U, V, qq, cu, cv, sigma)
    Du2, Dv2 = _field_to_full(gu, gv, gx, gy, X, Y)
    return gu, gv, Du2, Dv2, U, V, qq


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    n = A.shape[0]

    ra = A - G
    rb = B - G

    a = nd.gaussian_filter(ra, sigma=0.75, mode='nearest')
    b = nd.gaussian_filter(rb, sigma=0.75, mode='nearest')
    a = a - nd.gaussian_filter(a, sigma=5.0, mode='nearest')
    b = b - nd.gaussian_filter(b, sigma=5.0, mode='nearest')

    Y, X = np.mgrid[0:n, 0:n].astype(float)

    # Coarse translation initialization on the full window.
    hann = np.outer(np.hanning(n), np.hanning(n))
    dx0, dy0, q0 = _peak(a, b, hann, 12, n)
    if (not np.isfinite(q0)) or q0 < 0.04 or np.hypot(dx0, dy0) > 8.5:
        dx0, dy0 = 0.0, 0.0

    Du = np.full((n, n), dx0, dtype=float)
    Dv = np.full((n, n), dy0, dtype=float)

    bcoef = nd.spline_filter(b, order=3, mode='nearest')

    # Coarse-to-fine deformation passes.
    gx1 = 31.5 + 16.0 * np.arange(5)
    gy1 = gx1.copy()
    _, _, Du, Dv, _, _, _ = _do_pass(
        a, bcoef, Du, Dv, gx1, gy1,
        48, 10, 64, _make_taper(48), 0.90, X, Y
    )

    gx2 = 15.5 + 16.0 * np.arange(7)
    gy2 = gx2.copy()
    _, _, Du, Dv, _, _, _ = _do_pass(
        a, bcoef, Du, Dv, gx2, gy2,
        32, 6, 64, _make_taper(32), 0.80, X, Y
    )

    gx3 = 43.5 + 10.0 * np.arange(5)
    gy3 = gx3.copy()
    _, _, Du, Dv, U3, V3, Q3 = _do_pass(
        a, bcoef, Du, Dv, gx3, gy3,
        24, 4, 32, _make_taper(24), 0.65, X, Y
    )

    # Current field warped image for final central refinement.
    bw = _warp(bcoef, Du, Dv, X, Y)

    # Average current field over the requested central 10x10 pixels.
    dc_u = float(np.mean(Du[59:69, 59:69]))
    dc_v = float(np.mean(Dv[59:69, 59:69]))

    candidates = []

    def add_candidate(cu, cv, q, size_w, extra=1.0):
        if (not np.isfinite(cu)) or (not np.isfinite(cv)) or (not np.isfinite(q)):
            return
        baseq = max(float(q) - 0.10, 0.0)
        if baseq <= 0.0:
            return
        ru = cu - dc_u
        rv = cv - dc_v
        pen = np.exp(-(ru * ru + rv * rv) / 12.5)
        fac = (16.0 / float(size_w)) ** 1.3
        ww = (baseq * baseq) * pen * fac * float(extra)
        if np.hypot(cu, cv) > 9.5:
            ww = 0.0
        if ww > 0.0:
            candidates.append((float(cu), float(cv), float(ww)))

    for w, N in ((12, 32), (16, 32), (24, 32), (32, 64)):
        start = int(round(63.5 - w / 2.0 + 0.5))
        tap = _make_taper(w)
        rx, ry, q = _peak(
            a[start:start + w, start:start + w],
            bw[start:start + w, start:start + w],
            tap, 4, N
        )
        add_candidate(dc_u + rx, dc_v + ry, q, w)

    # Broad, centrally weighted fallback window.
    w = 48
    start = int(round(63.5 - w / 2.0 + 0.5))
    yy, xx = np.mgrid[0:w, 0:w].astype(float)
    c = (w - 1) / 2.0
    tap_g = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 11.0 ** 2))
    rx, ry, q = _peak(
        a[start:start + w, start:start + w],
        bw[start:start + w, start:start + w],
        tap_g, 4, 64
    )
    add_candidate(dc_u + rx, dc_v + ry, q, 48, extra=0.8)

    # Unsmoothed central vector from the last deformation grid.
    add_candidate(float(U3[2, 2]), float(V3[2, 2]), float(Q3[2, 2]), 24, extra=0.6)

    if not candidates:
        return dc_u, dc_v

    sw = sum(c[2] for c in candidates)
    if sw <= 1e-12:
        return dc_u, dc_v
    su = sum(c[0] * c[2] for c in candidates) / sw
    sv = sum(c[1] * c[2] for c in candidates) / sw
    return float(su), float(sv)
