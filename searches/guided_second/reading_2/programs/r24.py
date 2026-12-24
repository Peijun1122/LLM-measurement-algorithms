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


def _match_at(T, S, yc, xc, r, R, w, sw, pred_x, pred_y):
    patch = T[yc - r:yc + r + 1, xc - r:xc + r + 1]
    if patch.shape != w.shape:
        return None
    pm = float(np.sum(w * patch) / sw)
    pt = patch - pm
    varp = float(np.sum(w * pt * pt))
    if varp < 1e-7:
        return None

    ix = int(round(pred_x))
    iy = int(round(pred_y))
    y0r = yc - r + iy - R
    x0r = xc - r + ix - R
    y1r = yc + r + iy + R + 1
    x1r = xc + r + ix + R + 1
    if y0r < 0 or x0r < 0 or y1r > S.shape[0] or x1r > S.shape[1]:
        return None
    region = S[y0r:y1r, x0r:x1r]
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
    if i <= 0 or j <= 0 or i >= C.shape[1] - 1 or j >= C.shape[0] - 1:
        return None

    C2 = C.copy()
    yy0, yy1 = max(0, j - 2), min(C.shape[0], j + 3)
    xx0, xx1 = max(0, i - 2), min(C.shape[1], i + 3)
    C2[yy0:yy1, xx0:xx1] = -2.0
    second = float(C2.max()) if C2.size else -2.0
    prom = cmax - second
    if prom < 0.008:
        return None

    sx = _p3(C[j, i - 1], C[j, i], C[j, i + 1])
    sy = _p3(C[j - 1, i], C[j, i], C[j + 1, i])
    dx = float(ix - R + i) + sx
    dy = float(iy - R + j) + sy
    if abs(dx) > 9.2 or abs(dy) > 9.2 or np.hypot(dx, dy) > 9.2:
        return None

    conf = max(cmax, 0.0) ** 2 * max(prom, 1e-4)
    return dx, dy, conf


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


def _quad_eval(coef, x, y):
    X = x / 10.0
    Y = y / 10.0
    return float(coef[0] + coef[1] * X + coef[2] * Y + coef[3] * X * X + coef[4] * X * Y + coef[5] * Y * Y)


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
    px, py, pu, pv, pw, pe = [], [], [], [], [], []

    for oy in offs:
        for ox in offs:
            yc = 64 + oy
            xc = 64 + ox
            mf = _match(sa, sb, yc, xc, r, R, w, sw)
            mb = _match(sb, sa, yc, xc, r, R, w, sw)
            if mf is None and mb is None:
                continue
            if mf is None:
                dx, dy, conf = -mb[0], -mb[1], mb[2]
                er = 0.60
            elif mb is None:
                dx, dy, conf = mf[0], mf[1], mf[2]
                er = 0.60
            else:
                wf, wb = mf[2], mb[2]
                ws = wf + wb + 1e-15
                dx = (wf * mf[0] - wb * mb[0]) / ws
                dy = (wf * mf[1] - wb * mb[1]) / ws
                conf = ws
                er = float(np.hypot(mf[0] + mb[0], mf[1] + mb[1]))
            if np.isfinite(dx) and np.isfinite(dy):
                px.append(xc - c0)
                py.append(yc - c0)
                pu.append(dx)
                pv.append(dy)
                pw.append(max(conf, 1e-10))
                pe.append(er)

    if len(px) < 3:
        return _fallback(sa, sb)

    xr = np.asarray(px, float)
    yr = np.asarray(py, float)
    zu = np.asarray(pu, float)
    zv = np.asarray(pv, float)
    base = np.asarray(pw, float)
    errs = np.asarray(pe, float)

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
        m2 = (8.25 - var_patch) / (scale * scale)
        u0 = float(cu[0] + (cu[3] + cu[5]) * m2)
        v0 = float(cv[0] + (cv[3] + cv[5]) * m2)
    else:
        u0 = float(cu[0])
        v0 = float(cv[0])

    if (not np.isfinite(u0)) or (not np.isfinite(v0)) or np.hypot(u0, v0) > 9.8:
        return _fallback(sa, sb)

    # Targeted local fine pass only for clear non-quadratic shear.
    if deg == 2 and m >= 16:
        selc = base > 0.12
        if int(selc.sum()) >= 12:
            ru = zu - D @ cu
            rv = zv - D @ cv
            r2 = float(np.median(np.hypot(ru[selc], rv[selc])))
            emed = float(np.median(errs[selc]))

            if r2 > 0.085 and emed < 0.55:
                rf_patch = 6
                Rf = 4
                yf, xf = np.mgrid[-rf_patch:rf_patch + 1, -rf_patch:rf_patch + 1].astype(float)
                rhof = np.hypot(xf, yf)
                wf = np.exp(-(xf * xf + yf * yf) / (2.0 * 2.6 ** 2))
                tf = 0.5 * (1.0 + np.cos(np.pi * np.clip((rhof - (rf_patch - 2.0)) / 2.0, 0.0, 1.0)))
                wf *= tf
                swf = float(wf.sum()) + 1e-12
                var_f = float(np.sum(wf * xf * xf) / swf)

                fpx, fpy, fpu, fpv, fpw, fpe = [], [], [], [], [], []
                foffs = (-6, 0, 6)
                for oy in foffs:
                    for ox in foffs:
                        yc = 64 + oy
                        xc = 64 + ox
                        xr_n = float(xc - c0)
                        yr_n = float(yc - c0)
                        predu = _quad_eval(cu, xr_n, yr_n)
                        predv = _quad_eval(cv, xr_n, yr_n)
                        mf = _match_at(sa, sb, yc, xc, rf_patch, Rf, wf, swf, predu, predv)
                        mb = _match_at(sb, sa, yc, xc, rf_patch, Rf, wf, swf, -predu, -predv)
                        if mf is None and mb is None:
                            continue
                        if mf is None:
                            dx, dy, conf = -mb[0], -mb[1], mb[2]
                            er = 0.60
                        elif mb is None:
                            dx, dy, conf = mf[0], mf[1], mf[2]
                            er = 0.60
                        else:
                            w1, w2 = mf[2], mb[2]
                            ws = w1 + w2 + 1e-15
                            dx = (w1 * mf[0] - w2 * mb[0]) / ws
                            dy = (w1 * mf[1] - w2 * mb[1]) / ws
                            conf = ws
                            er = float(np.hypot(mf[0] + mb[0], mf[1] + mb[1]))
                        if np.isfinite(dx) and np.isfinite(dy):
                            fpx.append(xr_n)
                            fpy.append(yr_n)
                            fpu.append(dx)
                            fpv.append(dy)
                            fpw.append(max(conf, 1e-10))
                            fpe.append(er)

                if len(fpx) >= 7:
                    fxr = np.asarray(fpx, float)
                    fyr = np.asarray(fpy, float)
                    fzu = np.asarray(fpu, float)
                    fzv = np.asarray(fpv, float)
                    fb = np.asarray(fpw, float)
                    fe = np.asarray(fpe, float)

                    fbase = fb * np.exp(-(fxr * fxr + fyr * fyr) / (2.0 * 7.0 ** 2))
                    fmx = float(fbase.max()) + 1e-15
                    fbase = fbase / fmx
                    fX = fxr / scale
                    fY = fyr / scale
                    fm = len(fX)
                    fD = np.stack([np.ones(fm), fX, fY, fX * fX, fX * fY, fY * fY], axis=1)
                    fcu = _fit_component(fD, fzu, fbase, 2)
                    fcv = _fit_component(fD, fzv, fbase, 2)

                    fsel = fbase > 0.10
                    if int(fsel.sum()) >= 5:
                        fru = fzu - fD @ fcu
                        frv = fzv - fD @ fcv
                        rf = float(np.median(np.hypot(fru[fsel], frv[fsel])))
                        ef = float(np.median(fe[fsel]))
                        mf2 = (8.25 - var_f) / (scale * scale)
                        uf0 = float(fcu[0] + (fcu[3] + fcu[5]) * mf2)
                        vf0 = float(fcv[0] + (fcv[3] + fcv[5]) * mf2)
                        diff = float(np.hypot(uf0 - u0, vf0 - v0))

                        if (np.isfinite(uf0) and np.isfinite(vf0) and
                                np.hypot(uf0, vf0) <= 9.8 and diff < 1.60):
                            a_res = float(np.clip((r2 - 0.085) / 0.10, 0.0, 1.0))
                            a_imp = float(np.clip((r2 - rf) / 0.08, 0.0, 1.0))
                            a_agr = float(np.clip((0.52 - ef) / 0.25, 0.0, 1.0))
                            a_dif = float(np.clip((diff - 0.10) / 0.30, 0.0, 1.0))
                            alpha = 0.65 * a_res * a_imp * a_agr * a_dif
                            if alpha > 0.02:
                                u0 = (1.0 - alpha) * u0 + alpha * uf0
                                v0 = (1.0 - alpha) * v0 + alpha * vf0

    if (not np.isfinite(u0)) or (not np.isfinite(v0)) or np.hypot(u0, v0) > 9.8:
        return _fallback(sa, sb)
    return float(u0), float(v0)
