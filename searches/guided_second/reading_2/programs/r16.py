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


def _match_arrays(patch, region, w, sw, R, cmin=0.14, pmin=0.008):
    if patch.shape != w.shape:
        return None
    pm = float(np.sum(w * patch) / sw)
    pt = patch - pm
    varp = float(np.sum(w * pt * pt))
    if varp < 1e-7:
        return None
    if region.shape != (2 * (w.shape[0] - 1 + R) + 1,) * 2:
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
    if not np.isfinite(cmax) or cmax < cmin:
        return None

    C2 = C.copy()
    y0, y1 = max(0, j - 2), min(C.shape[0], j + 3)
    x0, x1 = max(0, i - 2), min(C.shape[1], i + 3)
    C2[y0:y1, x0:x1] = -2.0
    second = float(C2.max()) if C2.size else -2.0
    prom = cmax - second
    if prom < pmin:
        return None

    sx = _p3(C[j, i - 1], C[j, i], C[j, i + 1]) if 0 < i < C.shape[1] - 1 else 0.0
    sy = _p3(C[j - 1, i], C[j, i], C[j + 1, i]) if 0 < j < C.shape[0] - 1 else 0.0
    dx = float(i - R) + sx
    dy = float(j - R) + sy
    if abs(dx) > R - 0.30 or abs(dy) > R - 0.30:
        return None

    conf = max(cmax, 0.0) ** 2 * max(prom, 1e-4)
    return dx, dy, conf


def _match_local(T, S, yc, xc, r, R, w, sw, cmin=0.14, pmin=0.008):
    patch = T[yc - r:yc + r + 1, xc - r:xc + r + 1]
    if patch.shape != w.shape:
        return None
    region = S[yc - r - R:yc + r + R + 1, xc - r - R:xc + r + R + 1]
    if region.shape != (2 * (r + R) + 1, 2 * (r + R) + 1):
        return None
    return _match_arrays(patch, region, w, sw, R, cmin, pmin)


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


def _iround_sym(v):
    if v >= 0.0:
        return int(np.floor(v + 0.5))
    return -int(np.floor(-v + 0.5))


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

    cu = _fit_component(D, zu, base, deg, 0.020)
    cv = _fit_component(D, zv, base, deg, 0.020)

    if deg == 2:
        m2 = (8.25 - var_patch) / (scale * scale)
        uc = float(cu[0] + (cu[3] + cu[5]) * m2)
        vc = float(cv[0] + (cv[3] + cv[5]) * m2)
    else:
        uc, vc = float(cu[0]), float(cv[0])

    if (not np.isfinite(uc)) or (not np.isfinite(vc)) or np.hypot(uc, vc) > 9.8:
        return _fallback(sa, sb)

    u0, v0 = uc, vc

    # Second pass only where the coarse quadratic genuinely fails to describe
    # the local field: fine symmetric patches then reduce shear averaging.
    if deg == 2 and m >= 9:
        ru = zu - D @ cu
        rv = zv - D @ cv
        sel = base > 0.12
        if int(sel.sum()) >= 5:
            rmed = float(np.median(np.hypot(ru[sel], rv[sel])))
            if rmed > 0.052:
                rf = 5
                Rf = 5
                yf, xf = np.mgrid[-rf:rf + 1, -rf:rf + 1].astype(float)
                rhof = np.hypot(xf, yf)
                wf = np.exp(-(xf * xf + yf * yf) / (2.0 * 2.15 ** 2))
                tapf = 0.5 * (1.0 + np.cos(np.pi * np.clip((rhof - (rf - 1.5)) / 1.5, 0.0, 1.0)))
                wf *= tapf
                swf = float(wf.sum()) + 1e-12
                if swf > 1e-6:
                    var_pf = float(np.sum(wf * xf * xf) / swf)
                    offs_f = (-6, 0, 6)
                    fx, fy, fzu, fzv, fw, fer = [], [], [], [], [], []
                    rmax = rf + Rf

                    for oy in offs_f:
                        for ox in offs_f:
                            yc = 64 + oy
                            xc = 64 + ox
                            Xn = np.array([(xc - c0) / scale])
                            Yn = np.array([(yc - c0) / scale])
                            pdu_a, pdv_a = _eval_field(cu, cv, deg, Xn, Yn)
                            pdu = float(pdu_a[0])
                            pdv = float(pdv_a[0])
                            qx = _iround_sym(pdu)
                            qy = _iround_sym(pdv)

                            patchA = sa[yc - rf:yc + rf + 1, xc - rf:xc + rf + 1]
                            patchB = sb[yc - rf:yc + rf + 1, xc - rf:xc + rf + 1]
                            yb, xb = yc + qy, xc + qx
                            ya, xa = yc - qy, xc - qx
                            if (yb - rmax < 0 or yb + rmax >= 128 or xb - rmax < 0 or xb + rmax >= 128 or
                                ya - rmax < 0 or ya + rmax >= 128 or xa - rmax < 0 or xa + rmax >= 128):
                                continue

                            regB = sb[yb - rmax:yb + rmax + 1, xb - rmax:xb + rmax + 1]
                            regA = sa[ya - rmax:ya + rmax + 1, xa - rmax:xa + rmax + 1]
                            mf = _match_arrays(patchA, regB, wf, swf, Rf, 0.17, 0.010)
                            mb = _match_arrays(patchB, regA, wf, swf, Rf, 0.17, 0.010)

                            if mf is None and mb is None:
                                continue
                            if mf is not None and mb is None:
                                dxf = qx + mf[0]
                                dyf = qy + mf[1]
                                conf = 0.5 * mf[2]
                                er = 0.45
                            elif mf is None and mb is not None:
                                dxf = qx - mb[0]
                                dyf = qy - mb[1]
                                conf = 0.5 * mb[2]
                                er = 0.45
                            else:
                                w1, w2 = mf[2], mb[2]
                                wsz = w1 + w2 + 1e-15
                                er = float(np.hypot(mf[0] + mb[0], mf[1] + mb[1]))
                                dxf = qx + (w1 * mf[0] - w2 * mb[0]) / wsz
                                dyf = qy + (w1 * mf[1] - w2 * mb[1]) / wsz
                                conf = wsz / (1.0 + (er / 0.65) ** 2)
                            if (not np.isfinite(dxf)) or (not np.isfinite(dyf)):
                                continue
                            if np.hypot(dxf, dyf) > 9.6:
                                continue
                            fx.append(xc - c0)
                            fy.append(yc - c0)
                            fzu.append(dxf)
                            fzv.append(dyf)
                            fw.append(max(conf, 1e-10))
                            fer.append(er)

                    nfx = len(fx)
                    if nfx >= 7:
                        fx = np.asarray(fx, float)
                        fy = np.asarray(fy, float)
                        fzu = np.asarray(fzu, float)
                        fzv = np.asarray(fzv, float)
                        fw = np.asarray(fw, float)
                        fer = np.asarray(fer, float)
                        fd2 = fx * fx + fy * fy
                        fw = fw * np.exp(-fd2 / (2.0 * 7.0 ** 2))
                        fmx = float(fw.max()) + 1e-15
                        fw = fw / fmx

                        fX = fx / scale
                        fY = fy / scale
                        Df = np.stack([np.ones(nfx), fX, fY, fX * fX, fX * fY, fY * fY], axis=1)
                        cfu = _fit_component(Df, fzu, fw, 2, 0.015)
                        cfv = _fit_component(Df, fzv, fw, 2, 0.015)
                        m2f = (8.25 - var_pf) / (scale * scale)
                        uf = float(cfu[0] + (cfu[3] + cfu[5]) * m2f)
                        vf = float(cfv[0] + (cfv[3] + cfv[5]) * m2f)

                        if np.isfinite(uf) and np.isfinite(vf) and np.hypot(uf, vf) <= 9.8:
                            fr_u = fzu - Df @ cfu
                            fr_v = fzv - Df @ cfv
                            rfmed = float(np.median(np.hypot(fr_u, fr_v)))
                            emed = float(np.median(fer))

                            a1 = float(np.clip((rmed - 0.052) / 0.10, 0.0, 1.0))
                            a2 = float(np.clip((0.58 - emed) / 0.28, 0.0, 1.0))
                            a3 = float(np.clip((nfx - 6.0) / 2.0, 0.0, 1.0))
                            a4 = float(np.clip((0.60 - rfmed) / 0.35, 0.0, 1.0))
                            alpha = a1 * a2 * a3 * a4
                            if alpha > 0.01:
                                u0 = (1.0 - alpha) * uc + alpha * uf
                                v0 = (1.0 - alpha) * vc + alpha * vf

    if (not np.isfinite(u0)) or (not np.isfinite(v0)) or np.hypot(u0, v0) > 9.8:
        return _fallback(sa, sb)
    return float(u0), float(v0)
