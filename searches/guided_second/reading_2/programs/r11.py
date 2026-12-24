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


def _match(T, S, yc, xc, r, R, w, sw, bx=0, by=0):
    patch = T[yc - r:yc + r + 1, xc - r:xc + r + 1]
    if patch.shape != w.shape:
        return None
    pm = float(np.sum(w * patch) / sw)
    pt = patch - pm
    varp = float(np.sum(w * pt * pt))
    if varp < 1e-7:
        return None

    cy = yc + by
    cx = xc + bx
    region = S[cy - r - R:cy + r + R + 1, cx - r - R:cx + r + R + 1]
    if region.shape != (2 * (r + R) + 1, 2 * (r + R) + 1):
        return None

    kernel = w * pt
    cross = signal.correlate2d(region, kernel, mode='valid')
    qsum = signal.correlate2d(region, w, mode='valid')
    qsum2 = signal.correlate2d(region * region, w, mode='valid')
    varq = np.maximum(qsum2 - qsum * qsum / sw, 1e-7)
    C = cross / (np.sqrt(varp * varq) + 1e-12)

    j, i = np.unravel_index(np.argmax(C), C.shape)
    cmax = float(C[j, i])
    if not np.isfinite(cmax) or cmax < 0.13:
        return None

    C2 = C.copy()
    C2[max(0, j - 2):min(C.shape[0], j + 3), max(0, i - 2):min(C.shape[1], i + 3)] = -2.0
    second = float(C2.max()) if C2.size else -2.0
    prom = cmax - second
    if prom < 0.006:
        return None

    sx = _p3(C[j, i - 1], C[j, i], C[j, i + 1]) if 0 < i < C.shape[1] - 1 else 0.0
    sy = _p3(C[j - 1, i], C[j, i], C[j + 1, i]) if 0 < j < C.shape[0] - 1 else 0.0
    dx = float(bx + i - R) + sx
    dy = float(by + j - R) + sy
    if abs(dx - bx) > R - 0.3 or abs(dy - by) > R - 0.3 or np.hypot(dx, dy) > 8.9:
        return None

    conf = max(cmax, 0.0) ** 2 * max(prom, 1e-4)
    return dx, dy, conf, cmax, prom


def _sym_match(T, S, yc, xc, r, R, w, sw, pdx=0.0, pdy=0.0):
    bx = int(np.rint(pdx))
    by = int(np.rint(pdy))
    mf = _match(T, S, yc, xc, r, R, w, sw, bx, by)
    mb = _match(S, T, yc, xc, r, R, w, sw, -bx, -by)
    if mf is None and mb is None:
        return None
    if mf is None:
        dx, dy, conf, cm, pr = -mb[0], -mb[1], mb[2], mb[3], mb[4]
        agree = 9.0
    elif mb is None:
        dx, dy, conf, cm, pr = mf[0], mf[1], mf[2], mf[3], mf[4]
        agree = 9.0
    else:
        wf, wb = mf[2], mb[2]
        ws = wf + wb + 1e-15
        er = float(np.hypot(mf[0] + mb[0], mf[1] + mb[1]))
        fac = 1.0 / (1.0 + (er / 0.55) ** 2)
        dx = (wf * mf[0] - wb * mb[0]) / ws
        dy = (wf * mf[1] - wb * mb[1]) / ws
        conf = ws * fac
        cm = 0.5 * (mf[3] + mb[3])
        pr = 0.5 * (mf[4] + mb[4])
        agree = er
    if not (np.isfinite(dx) and np.isfinite(dy)):
        return None
    return dx, dy, conf, cm, pr, agree


def _fft_peak(T, S):
    n = T.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = (n - 1) * 0.5
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 23.0 ** 2))
    sw = float(win.sum()) + 1e-12
    a = (T - float(np.sum(T * win) / sw)) * win
    b = (S - float(np.sum(S * win) / sw)) * win
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    mid = n // 2
    R = 11
    P = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(P), P.shape)
    dx, dy = float(i - R), float(j - R)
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
    w = np.maximum(base.copy(), 0.0)
    mx = float(w.max()) if w.size else 0.0
    if mx <= 0.0:
        w = np.ones_like(w)
    else:
        w = w / mx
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
        w = np.maximum(w * rw, 1e-9)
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


def _eval_field(cu, cv, deg, xr, yr, scale=10.0):
    X = np.asarray(xr, float) / scale
    Y = np.asarray(yr, float) / scale
    if deg == 2:
        u = cu[0] + cu[1] * X + cu[2] * Y + cu[3] * X * X + cu[4] * X * Y + cu[5] * Y * Y
        v = cv[0] + cv[1] * X + cv[2] * Y + cv[3] * X * X + cv[4] * X * Y + cv[5] * Y * Y
    elif deg == 1:
        u = cu[0] + cu[1] * X + cu[2] * Y
        v = cv[0] + cv[1] * X + cv[2] * Y
    else:
        u = np.full_like(X, cu[0])
        v = np.full_like(X, cv[0])
    return u, v


def _center_from_fit(cu, cv, deg, var_corr, scale=10.0):
    if deg == 2:
        c2 = (8.25 - var_corr) / (scale * scale)
        u0 = float(cu[0] + (cu[3] + cu[5]) * c2)
        v0 = float(cv[0] + (cv[3] + cv[5]) * c2)
    else:
        u0, v0 = float(cu[0]), float(cv[0])
    return u0, v0


def estimate(A, B, G):
    sa, sb = _prep(A, B, G)
    n = sa.shape[0]
    c0 = 63.5

    # Coarse r03-like pass: 17x17 patches, enough particles even when sparse.
    rc, Rc = 8, 9
    yy, xx = np.mgrid[-rc:rc + 1, -rc:rc + 1].astype(float)
    rho = np.hypot(xx, yy)
    wc = np.exp(-(xx * xx + yy * yy) / (2.0 * 3.6 ** 2))
    wc *= 0.5 * (1.0 + np.cos(np.pi * np.clip((rho - (rc - 2.0)) / 2.0, 0.0, 1.0)))
    swc = float(wc.sum()) + 1e-12
    var_c = float(np.sum(wc * (xx * xx + yy * yy)) / (2.0 * swc))

    offc = (-12, -6, 0, 6, 12)
    px, py, pu, pv, pw = [], [], [], [], []
    for oy in offc:
        for ox in offc:
            yc = 64 + oy
            xc = 64 + ox
            m = _sym_match(sa, sb, yc, xc, rc, Rc, wc, swc)
            if m is None:
                continue
            dx, dy, conf, cm, pr, ag = m
            px.append(xc - c0)
            py.append(yc - c0)
            pu.append(dx)
            pv.append(dy)
            pw.append(max(conf, 1e-8))

    if len(px) < 3:
        return _fallback(sa, sb)

    xr = np.asarray(px, float)
    yr = np.asarray(py, float)
    base_c = np.asarray(pw, float) * np.exp(-(xr * xr + yr * yr) / (2.0 * 11.5 ** 2))
    fitc = _fit_nodes(xr, yr, pu, pv, base_c, scale=10.0, reg2=0.020)
    if fitc is None:
        return _fallback(sa, sb)
    cuc, cvc, degc = fitc
    cu_c, cv_c = _center_from_fit(cuc, cvc, degc, var_c, 10.0)

    # Fine pass: 11x11 patches predicted by the coarse quadratic, no image warp.
    rf, Rf = 5, 6
    yyf, xxf = np.mgrid[-rf:rf + 1, -rf:rf + 1].astype(float)
    rhof = np.hypot(xxf, yyf)
    wf = np.exp(-(xxf * xxf + yyf * yyf) / (2.0 * 2.25 ** 2))
    wf *= 0.5 * (1.0 + np.cos(np.pi * np.clip((rhof - (rf - 2.0)) / 2.0, 0.0, 1.0)))
    swf = float(wf.sum()) + 1e-12
    var_f = float(np.sum(wf * (xxf * xxf + yyf * yyf)) / (2.0 * swf))

    offn = (-10, -5, 0, 5, 10)
    fine_nodes = []
    for oy in offn:
        for ox in offn:
            yc = 64 + oy
            xc = 64 + ox
            xrn = float(ox)
            yrn = float(oy)
            pred_u, pred_v = _eval_field(cuc, cvc, degc, np.array([xrn]), np.array([yrn]), 10.0)
            pdu = float(pred_u[0])
            pdv = float(pred_v[0])

            m = _sym_match(sa, sb, yc, xc, rf, Rf, wf, swf, pdu, pdv)
            if m is None:
                continue
            dx, dy, conf, cm, pr, ag = m
            if cm < 0.20 or pr < 0.010:
                continue
            if ag < 8.0 and ag > 1.1:
                continue
            if np.hypot(dx - pdu, dy - pdv) > 4.2:
                continue
            if np.hypot(dx, dy) > 9.0:
                continue
            fine_nodes.append((xrn, yrn, dx, dy, max(conf, 1e-8)))

    if len(fine_nodes) >= 4:
        fxr = np.asarray([q[0] for q in fine_nodes], float)
        fyr = np.asarray([q[1] for q in fine_nodes], float)
        fu = np.asarray([q[2] for q in fine_nodes], float)
        fv = np.asarray([q[3] for q in fine_nodes], float)
        fw = np.asarray([q[4] for q in fine_nodes], float)
        fw *= np.exp(-(fxr * fxr + fyr * fyr) / (2.0 * 9.0 ** 2))
        fitf = _fit_nodes(fxr, fyr, fu, fv, fw, scale=10.0, reg2=0.024)
        if fitf is not None:
            cuf, cvf, degf = fitf
            u0, v0 = _center_from_fit(cuf, cvf, degf, var_f, 10.0)
        else:
            u0, v0 = cu_c, cv_c
    else:
        u0, v0 = cu_c, cv_c

    if (not np.isfinite(u0)) or (not np.isfinite(v0)) or np.hypot(u0, v0) > 9.8:
        return _fallback(sa, sb)
    return float(u0), float(v0)
