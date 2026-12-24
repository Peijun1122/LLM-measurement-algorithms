import numpy as np
from scipy import ndimage as nd
from scipy import signal


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    ra = A - G
    rb = B - G
    sa = nd.gaussian_filter(ra, 0.75, mode='nearest') - nd.gaussian_filter(ra, 2.8, mode='nearest')
    sb = nd.gaussian_filter(rb, 0.75, mode='nearest') - nd.gaussian_filter(rb, 2.8, mode='nearest')
    both = np.concatenate((sa.ravel(), sb.ravel()))
    med = float(np.median(both))
    sa -= med
    sb -= med
    mad = 1.4826 * float(np.median(np.abs(both - med)))
    if mad < 1e-7:
        mad = float(np.std(both)) + 1e-7
    sa = np.clip(sa / mad, -10.0, 10.0)
    sb = np.clip(sb / mad, -10.0, 10.0)
    return sa, sb


def _match(T, S, yc, xc, r, R, w, sw):
    patch = T[yc - r:yc + r + 1, xc - r:xc + r + 1]
    if patch.shape != w.shape:
        return None
    pm = float(np.sum(w * patch) / sw)
    pt = patch - pm
    varp = float(np.sum(w * pt * pt))
    if varp < 1e-7:
        return None

    region = S[yc - r - R:yc + r + R + 1, xc - r - R:xc + r + R + 1]
    if region.shape != (2 * (r + R) + 1, 2 * (r + R) + 1):
        return None

    kernel = w * pt
    cross = signal.correlate2d(region, kernel, mode='valid')
    qsum = signal.correlate2d(region, w, mode='valid')
    qsum2 = signal.correlate2d(region * region, w, mode='valid')
    varq = qsum2 - qsum * qsum / sw
    varq = np.maximum(varq, 1e-7)
    C = cross / (np.sqrt(varp * varq) + 1e-12)

    j, i = np.unravel_index(np.argmax(C), C.shape)
    cmax = float(C[j, i])
    if not np.isfinite(cmax) or cmax < 0.14:
        return None

    C2 = C.copy()
    y0, y1 = max(0, j - 2), min(C.shape[0], j + 3)
    x0, x1 = max(0, i - 2), min(C.shape[1], i + 3)
    C2[y0:y1, x0:x1] = -2.0
    second = float(C2.max()) if C2.size else -2.0
    prom = cmax - second
    if prom < 0.008:
        return None

    sx = _p3(C[j, i - 1], C[j, i], C[j, i + 1]) if 0 < i < C.shape[1] - 1 else 0.0
    sy = _p3(C[j - 1, i], C[j, i], C[j + 1, i]) if 0 < j < C.shape[0] - 1 else 0.0
    dx = float(i - R) + sx
    dy = float(j - R) + sy
    if abs(dx) > R - 0.35 or abs(dy) > R - 0.35 or np.hypot(dx, dy) > 8.85:
        return None

    conf = max(cmax, 0.0) ** 2 * max(prom, 1e-4)
    return dx, dy, conf


def _energy_stats(patch, w, sw, xx, yy, var_patch):
    # Approximate the correlation energy distribution: bright positive
    # high-pass cores, softly thresholded against the unit-MAD noise.
    if patch.shape != w.shape:
        return 0.0, 0.0, var_patch, var_patch
    pm = float(np.sum(w * patch) / sw)
    pt = patch - pm
    e = np.maximum(pt - 1.2, 0.0) ** 2
    e *= w
    tot = float(e.sum())
    if tot < 1e-9:
        return 0.0, 0.0, var_patch, var_patch

    cxr = float(np.sum(e * xx) / tot)
    cyr = float(np.sum(e * yy) / tot)
    vxe = float(np.sum(e * (xx - cxr) ** 2) / tot)
    vye = float(np.sum(e * (yy - cyr) ** 2) / tot)

    # Shrink toward the ordinary patch weighting when the selected
    # energy is small (dim or empty windows), so noise cannot move nodes.
    sh = tot / (tot + 15.0)
    cx = sh * cxr
    cy = sh * cyr
    ex2 = (vxe + cxr * cxr) * sh + (1.0 - sh) * var_patch
    ey2 = (vye + cyr * cyr) * sh + (1.0 - sh) * var_patch
    vx = max(ex2 - cx * cx, 0.0)
    vy = max(ey2 - cy * cy, 0.0)
    return cx, cy, vx, vy


def _fft_peak(T, S):
    n = T.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = (n - 1) * 0.5
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 23.0 ** 2))
    sw = float(win.sum()) + 1e-12
    a = (T - np.sum(T * win) / sw) * win
    b = (S - np.sum(S * win) / sw) * win
    F = np.conj(np.fft.fft2(a)) * np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(F).real)
    mid = n // 2
    R = 11
    P = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(P), P.shape)
    dx = float(i - R)
    dy = float(j - R)
    if 0 < i < 2 * R:
        dx += _p3(float(P[j, i - 1]), float(P[j, i]), float(P[j, i + 1]))
    if 0 < j < 2 * R:
        dy += _p3(float(P[j - 1, i]), float(P[j, i]), float(P[j + 1, i]))
    return dx, dy


def _fallback(sa, sb):
    f = _fft_peak(sa, sb)
    b = _fft_peak(sb, sa)
    return 0.5 * (f[0] - b[0]), 0.5 * (f[1] - b[1])


def _fit_component(D, z, base, deg):
    w = np.maximum(base.copy(), 1e-12)
    coef = np.zeros(D.shape[1], float)
    for _ in range(4):
        H = D.T @ (D * w[:, None])
        tr = max(float(np.trace(H)), 1e-9)
        if deg == 2:
            reg = np.zeros(D.shape[1])
            reg[3:] = 0.020 * tr
            H = H + np.diag(reg + 1e-7 * tr + 1e-12)
        elif deg == 1:
            H = H + np.eye(D.shape[1]) * (1e-6 * tr + 1e-12)
        else:
            H = H + np.eye(1) * (1e-9 * tr + 1e-12)
        rhs = D.T @ (w * z)
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(H, rhs, rcond=None)[0]
        res = z - D @ coef
        sc = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 0.035
        lim = 3.0 * sc
        rw = np.ones_like(res)
        big = np.abs(res) > lim
        rw[big] = (lim / (np.abs(res[big]) + 1e-9)) ** 2
        w = np.maximum(base * rw, 1e-10)
    return coef


def estimate(A, B, G):
    sa, sb = _prep(A, B, G)
    r, R = 8, 9

    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    rho = np.hypot(xx, yy)
    w = np.exp(-(xx * xx + yy * yy) / (2.0 * 3.6 ** 2))
    taper = 0.5 * (1.0 + np.cos(np.pi * np.clip((rho - (r - 2.0)) / 2.0, 0.0, 1.0)))
    w *= taper
    sw = float(w.sum()) + 1e-12
    var_patch = float(np.sum(w * xx * xx) / sw)

    c0 = 63.5
    offs = (-12, -6, 0, 6, 12)
    px, py, pu, pv, pw, vx, vy = [], [], [], [], [], [], []

    for oy in offs:
        for ox in offs:
            yc = 64 + oy
            xc = 64 + ox
            mf = _match(sa, sb, yc, xc, r, R, w, sw)
            mb = _match(sb, sa, yc, xc, r, R, w, sw)
            if mf is None and mb is None:
                continue

            pa = sa[yc - r:yc + r + 1, xc - r:xc + r + 1]
            pb = sb[yc - r:yc + r + 1, xc - r:xc + r + 1]
            cxa, cya, vxa, vya = _energy_stats(pa, w, sw, xx, yy, var_patch)
            cxb, cyb, vxb, vyb = _energy_stats(pb, w, sw, xx, yy, var_patch)

            nx = float(xc - c0)
            ny = float(yc - c0)

            if mf is not None and mb is not None:
                dxf, dyf, wf = mf
                dxb, dyb, wb = mb
                ws = wf + wb + 1e-15
                dx = (wf * dxf - wb * dxb) / ws
                dy = (wf * dyf - wb * dyb) / ws

                # Midpoint of a source particle and its displaced image.
                pxf = nx + cxa + 0.5 * dxf
                pyf = ny + cya + 0.5 * dyf
                pxb = nx + cxb + 0.5 * dxb
                pyb = ny + cyb + 0.5 * dyb
                ex = (wf * pxf + wb * pxb) / ws
                ey = (wf * pyf + wb * pyb) / ws
                vvx = (wf * vxa + wb * vxb) / ws
                vvy = (wf * vya + wb * vyb) / ws
                conf = ws
            elif mf is not None:
                dxf, dyf, wf = mf
                dx, dy = dxf, dyf
                ex = nx + cxa + 0.5 * dxf
                ey = ny + cya + 0.5 * dyf
                vvx, vvy = vxa, vya
                conf = wf
            else:
                dxb, dyb, wb = mb
                dx, dy = -dxb, -dyb
                ex = nx + cxb + 0.5 * dxb
                ey = ny + cyb + 0.5 * dyb
                vvx, vvy = vxb, vyb
                conf = wb

            if np.isfinite(dx) and np.isfinite(dy) and np.isfinite(ex) and np.isfinite(ey):
                px.append(ex)
                py.append(ey)
                pu.append(dx)
                pv.append(dy)
                pw.append(max(conf, 1e-10))
                vx.append(max(vvx, 0.0))
                vy.append(max(vvy, 0.0))

    if len(px) < 3:
        return _fallback(sa, sb)

    xr = np.asarray(px, float)
    yr = np.asarray(py, float)
    zu = np.asarray(pu, float)
    zv = np.asarray(pv, float)
    base = np.asarray(pw, float)
    vx = np.asarray(vx, float)
    vy = np.asarray(vy, float)

    dist2 = xr * xr + yr * yr
    base *= np.exp(-dist2 / (2.0 * 11.5 ** 2))
    mx = float(base.max()) + 1e-15
    base = base / mx

    scale = 10.0
    X = xr / scale
    Y = yr / scale
    m = len(X)

    if m >= 9:
        deg = 2
        D = np.stack([np.ones(m), X, Y, X * X, X * Y, Y * Y], axis=1)
    elif m >= 4:
        deg = 1
        D = np.stack([np.ones(m), X, Y], axis=1)
    else:
        deg = 0
        D = np.ones((m, 1), float)

    cu = _fit_component(D, zu, base, deg)
    cv = _fit_component(D, zv, base, deg)

    if deg == 2:
        # Each patch displacement is an energy-weighted average over the
        # particles in that patch.  Remove its own curvature bias, with
        # the actual measured energy spread around the centroid, then
        # add the true central 10x10 spatial variance (8.25 px^2).
        for _ in range(2):
            bu = (cu[3] * vx + cu[5] * vy) / 100.0
            bv = (cv[3] * vx + cv[5] * vy) / 100.0
            cu = _fit_component(D, zu - bu, base, deg)
            cv = _fit_component(D, zv - bv, base, deg)
        add = 8.25 / 100.0
        u0 = float(cu[0] + (cu[3] + cu[5]) * add)
        v0 = float(cv[0] + (cv[3] + cv[5]) * add)
    else:
        u0 = float(cu[0])
        v0 = float(cv[0])

    if (not np.isfinite(u0)) or (not np.isfinite(v0)) or np.hypot(u0, v0) > 9.8:
        return _fallback(sa, sb)
    return u0, v0
