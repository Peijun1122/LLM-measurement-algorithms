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


def _match_arrays(patch, region, w, sw, R):
    if patch.shape != w.shape:
        return None
    pm = float(np.sum(w * patch) / sw)
    pt = patch - pm
    varp = float(np.sum(w * pt * pt))
    if varp < 1e-7:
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
    if abs(dx) > R - 0.30 or abs(dy) > R - 0.30:
        return None

    conf = max(cmax, 0.0) ** 2 * max(prom, 1e-4)
    return dx, dy, conf


def _match_local(T, S, yc, xc, r, R, w, sw):
    patch = T[yc - r:yc + r + 1, xc - r:xc + r + 1]
    if patch.shape != w.shape:
        return None
    region = S[yc - r - R:yc + r + R + 1, xc - r - R:xc + r + R + 1]
    if region.shape != (2 * (r + R) + 1, 2 * (r + R) + 1):
        return None
    return _match_arrays(patch, region, w, sw, R)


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
        dx += _p3(P[j, i - 1], P[j, i], P[j, i + 1])
    if 0 < j < 2 * R:
        dy += _p3(P[j - 1, i], P[j, i], P[j + 1, i])
    return dx, dy


def _fallback(sa, sb):
    f = _fft_peak(sa, sb)
    b = _fft_peak(sb, sa)
    return 0.5 * (f[0] - b[0]), 0.5 * (f[1] - b[1])


def _fit_component(D, z, base, deg, reg2=0.020):
    w = np.maximum(base.copy(), 1e-12)
    coef = np.zeros(D.shape[1], float)
    for _ in range(4):
        H = D.T @ (D * w[:, None])
        tr = max(float(np.trace(H)), 1e-9)
        if deg == 2:
            reg = np.zeros(D.shape[1])
            reg[3:] = reg2 * tr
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


def _fit_nodes(xr, yr, zu, zv, base, scale=10.0, reg2=0.020):
    xr = np.asarray(xr, float)
    yr = np.asarray(yr, float)
    zu = np.asarray(zu, float)
    zv = np.asarray(zv, float)
    base = np.asarray(base, float)
    m = len(xr)
    if m == 0:
        return None
    if m >= 9:
        deg = 2
    elif m >= 4:
        deg = 1
    else:
        deg = 0
    X = xr / scale
    Y = yr / scale
    if deg == 2:
        D = np.stack([np.ones(m), X, Y, X * X, X * Y, Y * Y], axis=1)
    elif deg == 1:
        D = np.stack([np.ones(m), X, Y], axis=1)
    else:
        D = np.ones((m, 1), float)
    cu = _fit_component(D, zu, base, deg, reg2)
    cv = _fit_component(D, zv, base, deg, reg2)
    return cu, cv, deg


def _eval_field(cu, cv, deg, X, Y):
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    if deg == 2:
        u = cu[0] + cu[1] * X + cu[2] * Y + cu[3] * X * X + cu[4] * X * Y + cu[5] * Y * Y
        v = cv[0] + cv[1] * X + cv[2] * Y + cv[3] * X * X + cv[4] * X * Y + cv[5] * Y * Y
    elif deg == 1:
        u = cu[0] + cu[1] * X + cu[2] * Y
        v = cv[0] + cv[1] * X + cv[2] * Y
    else:
        u = np.full_like(X, cu[0])
        v = np.full_like(Y, cv[0])
    return u, v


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
    px, py, pu, pv, pw = [], [], [], [], []

    # Coarse symmetric patch-ZNCC field (r13 backbone).
    for oy in offs:
        for ox in offs:
            yc = 64 + oy
            xc = 64 + ox
            mf = _match_local(sa, sb, yc, xc, r, R, w, sw)
            mb = _match_local(sb, sa, yc, xc, r, R, w, sw)
            if mf is None and mb is None:
                continue
            if mf is None:
                dx, dy, conf = -mb[0], -mb[1], mb[2]
            elif mb is None:
                dx, dy, conf = mf[0], mf[1], mf[2]
            else:
                wf, wb = mf[2], mb[2]
                ws = wf + wb + 1e-15
                dx = (wf * mf[0] - wb * mb[0]) / ws
                dy = (wf * mf[1] - wb * mb[1]) / ws
                conf = ws
            if np.isfinite(dx) and np.isfinite(dy):
                px.append(xc - c0)
                py.append(yc - c0)
                pu.append(dx)
                pv.append(dy)
                pw.append(max(conf, 1e-10))

    if len(px) < 3:
        return _fallback(sa, sb)

    xr = np.asarray(px, float)
    yr = np.asarray(py, float)
    zu = np.asarray(pu, float)
    zv = np.asarray(pv, float)
    base = np.asarray(pw, float)
    dist2 = xr * xr + yr * yr
    base *= np.exp(-dist2 / (2.0 * 11.5 ** 2))
    mx = float(base.max()) + 1e-15
    base = base / mx

    fitc = _fit_nodes(xr, yr, zu, zv, base, 10.0, 0.020)
    if fitc is None:
        return _fallback(sa, sb)
    cuc, cvc, degc = fitc

    if degc == 2:
        mc = (8.25 - var_patch) / 100.0
        cu0 = float(cuc[0] + (cuc[3] + cuc[5]) * mc)
        cv0 = float(cvc[0] + (cvc[3] + cvc[5]) * mc)
    else:
        cu0, cv0 = float(cuc[0]), float(cvc[0])

    # Deformation-compensated residual pass. The coarse quadratic removes
    # local shear/curvature within each patch; only the residual is matched.
    sa_sp = nd.spline_filter(sa, order=3, mode='nearest')
    sb_sp = nd.spline_filter(sb, order=3, mode='nearest')
    Rf = 5
    rr = r + Rf
    yyg, xxg = np.mgrid[-rr:rr + 1, -rr:rr + 1].astype(float)

    fxr, fyr, fu, fv, fw = [], [], [], [], []
    for oy in offs:
        for ox in offs:
            yc = 64 + oy
            xc = 64 + ox
            x0f = (xc - c0) / 10.0
            y0f = (yc - c0) / 10.0
            pdu_a, pdv_a = _eval_field(cuc, cvc, degc,
                                       np.array([x0f]), np.array([y0f]))
            pdu = float(pdu_a[0])
            pdv = float(pdv_a[0])

            ygrid = yc + yyg
            xgrid = xc + xxg
            Xg = (xgrid - c0) / 10.0
            Yg = (ygrid - c0) / 10.0
            du_g, dv_g = _eval_field(cuc, cvc, degc, Xg, Yg)

            patchA = sa[yc - r:yc + r + 1, xc - r:xc + r + 1]
            patchB = sb[yc - r:yc + r + 1, xc - r:xc + r + 1]

            regB = nd.map_coordinates(
                sb_sp, [ygrid + dv_g, xgrid + du_g],
                order=3, mode='nearest', prefilter=False)
            regA = nd.map_coordinates(
                sa_sp, [ygrid - dv_g, xgrid - du_g],
                order=3, mode='nearest', prefilter=False)

            mf = _match_arrays(patchA, regB, w, sw, Rf)
            mb = _match_arrays(patchB, regA, w, sw, Rf)

            if mf is None and mb is None:
                continue
            if mf is None:
                rx, ry, conf = -mb[0], -mb[1], mb[2]
            elif mb is None:
                rx, ry, conf = mf[0], mf[1], mf[2]
            else:
                wf, wb = mf[2], mb[2]
                ws = wf + wb + 1e-15
                rx = (wf * mf[0] - wb * mb[0]) / ws
                ry = (wf * mf[1] - wb * mb[1]) / ws
                conf = ws

            du_node = pdu + rx
            dv_node = pdv + ry
            if (not np.isfinite(du_node)) or (not np.isfinite(dv_node)):
                continue
            if np.hypot(du_node, dv_node) > 9.2:
                continue

            fxr.append(xc - c0)
            fyr.append(yc - c0)
            fu.append(du_node)
            fv.append(dv_node)
            fw.append(max(conf, 1e-10))

    if len(fxr) >= 9:
        fxr = np.asarray(fxr, float)
        fyr = np.asarray(fyr, float)
        fu = np.asarray(fu, float)
        fv = np.asarray(fv, float)
        fw = np.asarray(fw, float)
        fd2 = fxr * fxr + fyr * fyr
        fw *= np.exp(-fd2 / (2.0 * 11.5 ** 2))
        fmx = float(fw.max()) + 1e-15
        fw = fw / fmx
        fitf = _fit_nodes(fxr, fyr, fu, fv, fw, 10.0, 0.020)
        if fitf is not None:
            cuf, cvf, degf = fitf
            if degf == 2:
                mf_corr = (8.25 if degc == 2 else (8.25 - var_patch)) / 100.0
                u0 = float(cuf[0] + (cuf[3] + cuf[5]) * mf_corr)
                v0 = float(cvf[0] + (cvf[3] + cvf[5]) * mf_corr)
            else:
                u0, v0 = float(cuf[0]), float(cvf[0])
            if np.isfinite(u0) and np.isfinite(v0) and np.hypot(u0, v0) <= 9.8:
                return u0, v0

    if (not np.isfinite(cu0)) or (not np.isfinite(cv0)) or np.hypot(cu0, cv0) > 9.8:
        return _fallback(sa, sb)
    return float(cu0), float(cv0)
