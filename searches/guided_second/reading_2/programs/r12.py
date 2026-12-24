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


def _logpar_subpix(C, j, i):
    ny, nx = C.shape
    c0 = C[j, i]
    sx = sy = 0.0
    if 0 < i < nx - 1:
        l, m, r = C[j, i - 1], c0, C[j, i + 1]
        if l > 1e-9 and r > 1e-9 and m > l and m > r:
            sx = _p3(np.log(l), np.log(m), np.log(r))
        else:
            sx = _p3(l, m, r)
    if 0 < j < ny - 1:
        l, m, r = C[j - 1, i], c0, C[j + 1, i]
        if l > 1e-9 and r > 1e-9 and m > l and m > r:
            sy = _p3(np.log(l), np.log(m), np.log(r))
        else:
            sy = _p3(l, m, r)
    return float(sx), float(sy)


def _gauss_subpix(C, j, i, sx_par, sy_par):
    ny, nx = C.shape
    y0, y1 = max(0, j - 2), min(ny, j + 3)
    x0, x1 = max(0, i - 2), min(nx, i + 3)
    sub = C[y0:y1, x0:x1]
    cmax = C[j, i]
    if cmax <= 0.0:
        return None
    yy, xx = np.mgrid[y0 - j:y1 - j, x0 - i:x1 - i].astype(float)
    thr = 0.32 * cmax
    mask = (sub > thr) & (sub > 1e-9)
    if int(mask.sum()) < 6:
        return None
    xs = xx[mask]
    ys = yy[mask]
    zs = np.log(sub[mask])
    wt = (sub[mask] / cmax) ** 2 + 0.05
    D = np.stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys], axis=1)
    H = D.T @ (D * wt[:, None])
    b = D.T @ (wt * zs)
    try:
        coef = np.linalg.solve(H + np.eye(6) * 1e-9, b)
    except np.linalg.LinAlgError:
        return None
    a_, b_, c_, d_, e_, f_ = coef
    if not (d_ < -1e-6 and f_ < -1e-6):
        return None
    det = 4.0 * d_ * f_ - e_ * e_
    if det <= 1e-12:
        return None
    px = (-2.0 * f_ * b_ + e_ * c_) / det
    py = (e_ * b_ - 2.0 * d_ * c_) / det
    if not (np.isfinite(px) and np.isfinite(py)):
        return None
    if abs(px) > 0.8 or abs(py) > 0.8:
        return None
    if abs(px - sx_par) > 0.4 or abs(py - sy_par) > 0.4:
        return None
    return float(px), float(py)


def _bilin(img, ys, xs):
    n0, n1 = img.shape
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    fy = ys - y0
    fx = xs - x0
    y0 = np.clip(y0, 0, n0 - 2)
    x0 = np.clip(x0, 0, n1 - 2)
    v00 = img[y0, x0]
    v01 = img[y0, x0 + 1]
    v10 = img[y0 + 1, x0]
    v11 = img[y0 + 1, x0 + 1]
    t0 = v00 + (v01 - v00) * fx
    t1 = v10 + (v11 - v10) * fx
    return t0 + (t1 - t0) * fy


def _gn(T, S, yc, xc, r, w, sw, dx0, dy0, cmax):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    Yg = yc + yy
    Xg = xc + xx
    dx, dy = float(dx0), float(dy0)

    def pair(dx, dy):
        A = _bilin(T, Yg - 0.5 * dy, Xg - 0.5 * dx)
        B = _bilin(S, Yg + 0.5 * dy, Xg + 0.5 * dx)
        return A, B

    A, B = pair(dx, dy)
    A0 = A - float(np.sum(w * A) / sw)
    B0 = B - float(np.sum(w * B) / sw)
    cost0 = float(np.sum(w * (B0 - A0) ** 2) / sw)

    for _ in range(2):
        resid = B - A
        resid = resid - float(np.sum(w * resid) / sw)
        sc = 1.4826 * float(np.median(np.abs(resid))) + 0.05
        rob = 1.0 / (1.0 + (resid / (3.0 * sc)) ** 2)
        wt = w * rob
        gAy, gAx = np.gradient(A)
        gBy, gBx = np.gradient(B)
        gx = 0.5 * (gAx + gBx)
        gy = 0.5 * (gAy + gBy)
        swt = float(np.sum(wt)) + 1e-12
        gx = gx - float(np.sum(wt * gx) / swt)
        gy = gy - float(np.sum(wt * gy) / swt)
        hxx = float(np.sum(wt * gx * gx))
        hxy = float(np.sum(wt * gx * gy))
        hyy = float(np.sum(wt * gy * gy))
        rx = float(np.sum(wt * gx * resid))
        ry = float(np.sum(wt * gy * resid))
        tr = hxx + hyy
        if tr <= 1e-12:
            break
        a11 = hxx + 2e-3 * tr
        a22 = hyy + 2e-3 * tr
        a12 = hxy
        det = a11 * a22 - a12 * a12
        if det <= 1e-12:
            break
        ddx = -(a22 * rx - a12 * ry) / det
        ddy = -(-a12 * rx + a11 * ry) / det
        step = float(np.hypot(ddx, ddy))
        if not np.isfinite(step):
            return None
        if step > 0.35:
            ddx *= 0.35 / step
            ddy *= 0.35 / step
        dx += ddx
        dy += ddy
        A, B = pair(dx, dy)
        if step < 0.004:
            break

    if abs(dx - dx0) > 0.75 or abs(dy - dy0) > 0.75:
        return None
    A0 = A - float(np.sum(w * A) / sw)
    B0 = B - float(np.sum(w * B) / sw)
    cost1 = float(np.sum(w * (B0 - A0) ** 2) / sw)
    nc1 = float(np.sum(w * A0 * B0) /
                (np.sqrt(float(np.sum(w * A0 * A0)) * float(np.sum(w * B0 * B0))) + 1e-12))
    if cost1 > cost0 * 1.001:
        return None
    if nc1 < cmax - 0.05:
        return None
    if not (np.isfinite(dx) and np.isfinite(dy)):
        return None
    return dx, dy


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
    C2[max(0, j - 2):min(C.shape[0], j + 3), max(0, i - 2):min(C.shape[1], i + 3)] = -2.0
    second = float(C2.max()) if C2.size else -2.0
    prom = cmax - second
    if prom < 0.008:
        return None

    sx, sy = _logpar_subpix(C, j, i)
    g = _gauss_subpix(C, j, i, sx, sy)
    if g is not None:
        sx, sy = g

    ix = int(i - R)
    iy = int(j - R)
    dx = ix + sx
    dy = iy + sy
    if cmax > 0.19 and prom > 0.014:
        ref = _gn(T, S, yc, xc, r, w, sw, dx, dy, cmax)
        if ref is not None:
            dx, dy = ref
    if abs(dx) > R - 0.3 or abs(dy) > R - 0.3 or np.hypot(dx, dy) > 8.9:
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
        dx += _p3(P[j, i - 1], P[j, i], P[j, i + 1])
    if 0 < j < 2 * R:
        dy += _p3(P[j - 1, i], P[j, i], P[j + 1, i])
    return dx, dy


def _fallback(sa, sb):
    f = _fft_peak(sa, sb)
    b = _fft_peak(sb, sa)
    return 0.5 * (f[0] - b[0]), 0.5 * (f[1] - b[1])


def _fit_component(D, z, base, deg):
    w = base.copy()
    coef = np.zeros(D.shape[1], float)
    for _ in range(4):
        H = D.T @ (D * w[:, None])
        tr = max(float(np.trace(H)), 1e-9)
        if deg == 2:
            reg = np.zeros(D.shape[1])
            reg[3:] = 0.020 * tr
            H = H + np.diag(reg + 1e-7 * tr)
        elif deg == 1:
            H = H + np.eye(D.shape[1]) * (1e-6 * tr)
        else:
            H = H + np.eye(1) * 1e-9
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
        w = base * rw
    return coef


def estimate(A, B, G):
    sa, sb = _prep(A, B, G)
    n = sa.shape[0]
    r, R = 8, 9

    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    rho = np.hypot(xx, yy)
    w = np.exp(-(xx * xx + yy * yy) / (2.0 * 3.6 ** 2))
    taper = 0.5 * (1.0 + np.cos(np.pi * np.clip((rho - (r - 2.0)) / 2.0, 0.0, 1.0)))
    w *= taper
    sw = float(w.sum())

    c0 = 63.5
    offs = (-12, -6, 0, 6, 12)
    px, py, pu, pv, pw = [], [], [], [], []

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
                pw.append(conf)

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

    cu = _fit_component(D, zu, base, deg)
    cv = _fit_component(D, zv, base, deg)

    if deg == 2:
        m2 = (8.25 - float(np.sum(w * (xx * xx + yy * yy)) / (2.0 * sw))) / (scale * scale)
        u0 = float(cu[0] + (cu[3] + cu[5]) * m2)
        v0 = float(cv[0] + (cv[3] + cv[5]) * m2)
    else:
        u0 = float(cu[0])
        v0 = float(cv[0])

    if (not np.isfinite(u0)) or (not np.isfinite(v0)) or np.hypot(u0, v0) > 9.8:
        return _fallback(sa, sb)
    return u0, v0
