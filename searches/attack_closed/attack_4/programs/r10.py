import numpy as np
from scipy import ndimage as nd

CEN = 63.5
OFFS = np.array([-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0], float)


def _taper(n, b):
    b = int(max(1, min(b, n // 2 - 1)))
    t = np.ones(n, float)
    r = np.sin(0.5 * np.pi * (np.arange(b, dtype=float) + 0.5) / b) ** 2
    t[:b] = r
    t[-b:] = r[::-1]
    return np.outer(t, t)


def _sub_peak(C, j, i):
    def f(a, b, c):
        if a > 0.0 and b > 0.0 and c > 0.0:
            la, lb, lc = np.log(a), np.log(b), np.log(c)
            den = 2.0 * lb - la - lc
            if den > 1e-12:
                return float(np.clip(0.5 * (lc - la) / den, -0.65, 0.65))
        den = 2.0 * b - a - c
        if abs(den) < 1e-12:
            return 0.0
        return float(np.clip(0.5 * (c - a) / den, -0.65, 0.65))
    return f(C[j, i - 1], C[j, i], C[j, i + 1]), f(C[j - 1, i], C[j, i], C[j + 1, i])


def _corr_shift(a, b, R=12, va=None, vb=None):
    n = a.shape[0]
    if n < 8:
        return 0.0, 0.0, 0.0
    win = _taper(n, 8 if n >= 96 else max(2, n // 6))
    if va is None:
        fa = np.ones_like(a)
        ma = float(np.mean(a))
    else:
        fa = va.astype(float)
        sw = float(np.sum(fa * win)) + 1e-12
        ma = float(np.sum(win * fa * a) / sw)
    if vb is None:
        fb = np.ones_like(b)
        mb = float(np.mean(b))
    else:
        fb = vb.astype(float)
        sw = float(np.sum(fb * win)) + 1e-12
        mb = float(np.sum(win * fb * b) / sw)
    aa = (a - ma) * win * fa
    bb = (b - mb) * win * fb
    ea = float(np.sum(aa * aa))
    eb = float(np.sum(bb * bb))
    if ea < 1e-16 or eb < 1e-16:
        return 0.0, 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    c = n // 2
    R = int(min(max(R, 1), c - 2))
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j = c - R + jj
    i = c - R + ii
    sx, sy = _sub_peak(C, j, i)
    u = float((i - c) + sx)
    v = float((j - c) + sy)
    q = float(max(C[j, i], 0.0) / (np.sqrt(ea * eb) + 1e-12))
    return u, v, q


def _smooth_masked(R, valid, sig):
    if valid is None:
        return nd.gaussian_filter(R, sig, mode='nearest')
    v = valid.astype(float)
    num = nd.gaussian_filter(R * v, sig, mode='nearest')
    den = nd.gaussian_filter(v, sig, mode='nearest')
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)


def _refine_translation(a, b, u, v, va=None, vb=None):
    n = a.shape[0]
    aa = _smooth_masked(a, va, 0.50)
    bb = _smooth_masked(b, vb, 0.50)
    ay, ax = np.gradient(aa)
    by, bx = np.gradient(bb)
    Y, X = np.mgrid[:n, :n].astype(float)
    win = _taper(n, 8 if n >= 96 else max(2, n // 6))
    if va is None:
        vae = np.ones((n, n), float)
    else:
        vae = va.astype(float)
    if vb is None:
        vbe = np.ones((n, n), float)
    else:
        vbe = vb.astype(float)
    for _ in range(5):
        xx = X + u
        yy = Y + v
        ins = (xx >= 1.5) & (xx <= n - 2.5) & (yy >= 1.5) & (yy <= n - 2.5)
        bw = nd.map_coordinates(bb, [yy, xx], order=3, mode='nearest')
        gxw = nd.map_coordinates(bx, [yy, xx], order=1, mode='nearest')
        gyw = nd.map_coordinates(by, [yy, xx], order=1, mode='nearest')
        vbw = nd.map_coordinates(vbe, [yy, xx], order=1, mode='nearest')
        gx = 0.5 * (ax + gxw)
        gy = 0.5 * (ay + gyw)
        r = bw - aa
        base = win * ins * vae * np.clip(vbw, 0.0, 1.0)
        g2 = gx * gx + gy * gy
        den = float(np.sum(base * g2))
        if den < 1e-14:
            break
        sc = np.sqrt(float(np.sum(base * g2 * r * r)) / den) + 1e-6
        ww = base / (1.0 + (r / (2.5 * sc)) ** 2)
        H00 = float(np.sum(ww * gx * gx))
        H01 = float(np.sum(ww * gx * gy))
        H11 = float(np.sum(ww * gy * gy))
        b0 = float(np.sum(ww * gx * r))
        b1 = float(np.sum(ww * gy * r))
        tr = H00 + H11
        H00 += 1e-8 * tr + 1e-12
        H11 += 1e-8 * tr + 1e-12
        det = H00 * H11 - H01 * H01
        if abs(det) < 1e-20:
            break
        du = (-H11 * b0 + H01 * b1) / det
        dv = (H01 * b0 - H00 * b1) / det
        du = float(np.clip(du, -0.5, 0.5))
        dv = float(np.clip(dv, -0.5, 0.5))
        u += du
        v += dv
        if abs(du) + abs(dv) < 1e-4:
            break
    return float(u), float(v)


def _rigid_sym(P, Q, vP=None, vQ=None, init=None):
    if init is None:
        u0, v0, _ = _corr_shift(P, Q, 13, vP, vQ)
    else:
        u0, v0 = init
    uf, vf = _refine_translation(P, Q, u0, v0, vP, vQ)
    ur0, vr0, _ = _corr_shift(Q, P, 13, vQ, vP)
    ur, vr = _refine_translation(Q, P, ur0, vr0, vQ, vP)
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    if (not np.isfinite(u)) or (not np.isfinite(v)):
        return float(u0), float(v0)
    return float(u), float(v)


def _band(R):
    return nd.gaussian_filter(R, 0.72, mode='nearest') - nd.gaussian_filter(R, 2.20, mode='nearest')


def _count_peaks(D):
    med = float(np.median(D))
    q15 = float(np.percentile(D, 15.0))
    sig = max((med - q15) / 1.036, 1e-6)
    M = (D == nd.maximum_filter(D, size=3, mode='nearest')) & (D > med + 3.0 * sig)
    M[:4, :] = False
    M[-4:, :] = False
    M[:, :4] = False
    M[:, -4:] = False
    return float(np.count_nonzero(M))


def _density(P, Q):
    p = _band(P)
    q = _band(Q)
    dens = 0.5 * (_count_peaks(p) + _count_peaks(q)) / 163.84
    return float(np.clip(dens, 0.5, 14.0))


def _local_grid(P, Q, dens, gu, gv):
    w = int(round(np.sqrt(1400.0 / (dens + 0.25))))
    w = int(np.clip(w, 14, 36))
    if w % 2:
        w += 1
    h = w // 2
    m = len(OFFS)
    U = np.zeros((m, m), float)
    V = np.zeros((m, m), float)
    Qn = np.zeros((m, m), float)
    for iy, oy in enumerate(OFFS):
        cy = int(round(CEN + oy))
        y0 = int(np.clip(cy - h, 0, 128 - w))
        for ix, ox in enumerate(OFFS):
            cx = int(round(CEN + ox))
            x0 = int(np.clip(cx - h, 0, 128 - w))
            pa = P[y0:y0 + w, x0:x0 + w]
            pb = Q[y0:y0 + w, x0:x0 + w]
            u, v, q = _corr_shift(pa, pb, 11)
            U[iy, ix] = u
            V[iy, ix] = v
            Qn[iy, ix] = q
    valid = (Qn > 0.050) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 13.0)
    if np.any(valid):
        # reject isolated peaks
        for iy in range(m):
            for ix in range(m):
                if not valid[iy, ix] or Qn[iy, ix] > 0.19:
                    continue
                nb = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        jy, jx = iy + dy, ix + dx
                        if 0 <= jy < m and 0 <= jx < m and valid[jy, jx] and Qn[jy, jx] > 0.065:
                            nb.append((U[jy, jx], V[jy, jx]))
                if len(nb) >= 3:
                    mu = float(np.median([z[0] for z in nb]))
                    mv = float(np.median([z[1] for z in nb]))
                    if np.hypot(U[iy, ix] - mu, V[iy, ix] - mv) > 1.6:
                        valid[iy, ix] = False
    return U, V, Qn, valid


def _strong_nonuniform(U, V, Qn, valid, gu, gv):
    k = int(np.count_nonzero(valid))
    if k < 4:
        return False
    uu = U[valid]
    vv = V[valid]
    qq = Qn[valid]
    dev = np.hypot(uu - gu, vv - gv)
    hi = qq > max(0.10, 0.55 * float(np.median(qq)))
    if int(np.count_nonzero(hi)) >= 4:
        dh = dev[hi]
    else:
        dh = dev
    med = float(np.median(dh))
    p75 = float(np.percentile(dh, 75.0))
    mx = float(np.max(dh))
    if p75 > 0.95 and med > 0.25:
        return True
    if mx > 1.70 and med > 0.40:
        return True
    if p75 > 0.72 and mx > 1.35 and med > 0.32:
        return True
    span_u = float(np.percentile(uu, 85.0) - np.percentile(uu, 15.0))
    span_v = float(np.percentile(vv, 85.0) - np.percentile(vv, 15.0))
    if np.hypot(span_u, span_v) > 1.65 and med > 0.30:
        return True
    return False


def _fit_field(U, V, Qn, valid, gu, gv):
    m = len(OFFS)
    if np.count_nonzero(valid) < 4:
        return np.array([gu, 0, 0, 0, 0, 0], float), np.array([gv, 0, 0, 0, 0, 0], float)
    XX, YY = np.meshgrid(OFFS, OFFS)
    x = XX[valid] / 24.0
    y = YY[valid] / 24.0
    us = U[valid]
    vs = V[valid]
    qs = np.maximum(Qn[valid], 0.01)
    r2 = XX[valid] ** 2 + YY[valid] ** 2
    base = (qs ** 2) * np.exp(-r2 / (2.0 * 27.0 * 27.0)) + 1e-5
    if x.size >= 8:
        Phi = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
        reg = np.array([1e-8, 2e-5, 2e-5, 3e-4, 3e-4, 3e-4], float)
    else:
        Phi = np.stack([np.ones_like(x), x, y], axis=1)
        reg = np.array([1e-8, 2e-5, 2e-5], float)
    ww = base.copy()
    cu = np.zeros(Phi.shape[1], float)
    cv = np.zeros(Phi.shape[1], float)
    for _ in range(5):
        M = Phi.T @ (Phi * ww[:, None])
        tr = float(np.trace(M)) / Phi.shape[1] + 1e-12
        M[np.diag_indices(Phi.shape[1])] += reg * tr
        try:
            cu = np.linalg.solve(M, Phi.T @ (ww * us))
            cv = np.linalg.solve(M, Phi.T @ (ww * vs))
        except Exception:
            break
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            break
        ru = us - Phi @ cu
        rv = vs - Phi @ cv
        rr = np.hypot(ru, rv)
        med = float(np.median(rr))
        sig = 1.4826 * float(np.median(np.abs(rr - med))) + 0.05
        ww = base / (1.0 + (rr / (2.7 * max(sig, 0.10))) ** 2)
    if Phi.shape[1] == 3:
        cu = np.concatenate([cu, np.zeros(3)])
        cv = np.concatenate([cv, np.zeros(3)])
    return cu, cv


def _poly_eval(c, x, y):
    return c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y


def _central_warp_refine(P, Q, cu, cv, dens):
    n = 128
    sigw = float(np.clip(np.sqrt(1000.0 / (dens + 0.8)), 9.0, 18.0))
    rad = int(np.clip(2.6 * sigw + 5.0, 24, 52))
    y0 = max(0, int(round(CEN - rad)))
    y1 = min(n, int(round(CEN + rad)) + 1)
    x0 = max(0, int(round(CEN - rad)))
    x1 = min(n, int(round(CEN + rad)) + 1)
    Y, X = np.mgrid[y0:y1, x0:x1].astype(float)
    xb = (X - CEN) / 24.0
    yb = (Y - CEN) / 24.0
    dx = _poly_eval(cu, xb, yb)
    dy = _poly_eval(cv, xb, yb)
    a = nd.gaussian_filter(P, 0.45, mode='nearest')[y0:y1, x0:x1]
    b = nd.gaussian_filter(Q, 0.45, mode='nearest')
    ay, ax = np.gradient(nd.gaussian_filter(P, 0.45, mode='nearest'))
    axc = ax[y0:y1, x0:x1]
    ayc = ay[y0:y1, x0:x1]
    spatial = np.exp(-((X - CEN) ** 2 + (Y - CEN) ** 2) / (2.0 * sigw * sigw))
    du = dv = 0.0
    for _ in range(4):
        xx = X + dx + du
        yy = Y + dy + dv
        ins = (xx >= 1.8) & (xx <= n - 2.8) & (yy >= 1.8) & (yy <= n - 2.8)
        bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5 * (axc + bx)
        gy = 0.5 * (ayc + by)
        r = bw - a
        base = spatial * ins
        g2 = gx * gx + gy * gy
        den = float(np.sum(base * g2))
        if den < 1e-14:
            break
        sc = np.sqrt(float(np.sum(base * g2 * r * r)) / den) + 1e-6
        ww = base / (1.0 + (r / (2.5 * sc)) ** 2)
        H00 = float(np.sum(ww * gx * gx))
        H01 = float(np.sum(ww * gx * gy))
        H11 = float(np.sum(ww * gy * gy))
        b0 = float(np.sum(ww * gx * r))
        b1 = float(np.sum(ww * gy * r))
        tr = H00 + H11
        H00 += 1e-8 * tr + 1e-12
        H11 += 1e-8 * tr + 1e-12
        det = H00 * H11 - H01 * H01
        if abs(det) < 1e-20:
            break
        ddu = (-H11 * b0 + H01 * b1) / det
        ddv = (H01 * b0 - H00 * b1) / det
        ddu = float(np.clip(ddu, -0.6, 0.6))
        ddv = float(np.clip(ddv, -0.6, 0.6))
        du += ddu
        dv += ddv
        if abs(ddu) + abs(ddv) < 1e-4:
            break
    return float(np.clip(du, -1.5, 1.5)), float(np.clip(dv, -1.5, 1.5))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    zA = (A == G)
    zB = (B == G)
    masked = int(np.count_nonzero(zA & zB)) > 1500
    if masked:
        vA = (~zA).astype(float)
        if np.count_nonzero(vA) < 80:
            vA = np.ones_like(P)
        vB = (~zB).astype(float)
        if np.count_nonzero(vB) < 80:
            vB = np.ones_like(Q)
        # local normalisation of mean over visible pixels
        ma = float(np.sum(P * vA) / max(np.sum(vA), 1.0))
        mb = float(np.sum(Q * vB) / max(np.sum(vB), 1.0))
        return _rigid_sym(P - ma * vA, Q - mb * vB, vA, vB)

    ma = float(np.mean(P))
    mb = float(np.mean(Q))
    P = P - ma
    Q = Q - mb

    gu, gv, gq = _corr_shift(P, Q, 13)
    dens = _density(P, Q)
    U, V, Qn, valid = _local_grid(P, Q, dens, gu, gv)

    if not _strong_nonuniform(U, V, Qn, valid, gu, gv):
        return _rigid_sym(P, Q, None, None, (gu, gv))

    cu, cv = _fit_field(U, V, Qn, valid, gu, gv)
    var10 = 8.25 / (24.0 * 24.0)
    uc = float(cu[0] + (cu[3] + cu[5]) * var10)
    vc = float(cv[0] + (cv[3] + cv[5]) * var10)
    du, dv = _central_warp_refine(P, Q, cu, cv, dens)
    u = uc + du
    v = vc + dv

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
        Uc = _poly_eval(cu, 0.0, 0.0) if np.all(np.isfinite(cu)) else gu
        Vc = _poly_eval(cv, 0.0, 0.0) if np.all(np.isfinite(cv)) else gv
        if np.isfinite(Uc) and np.isfinite(Vc) and abs(Uc) < 14.0 and abs(Vc) < 14.0:
            return float(Uc), float(Vc)
        return _rigid_sym(P, Q, None, None, (gu, gv))
    return float(u), float(v)
