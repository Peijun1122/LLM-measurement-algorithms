import numpy as np
from scipy import ndimage as nd

CEN = 63.5
CS = np.array([24.0, 44.0, 64.0, 84.0, 104.0], float)
STEP = 20.0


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


def _corr_shift(a, b, R=11, hann=False, va=None, vb=None):
    n = a.shape[0]
    if n < 8:
        return 0.0, 0.0, 0.0
    if hann:
        win = np.outer(np.hanning(n), np.hanning(n))
    else:
        win = _taper(n, min(12, max(4, n // 4)))
    if va is None:
        ma = float(np.mean(a))
        fa = np.ones_like(a)
    else:
        fa = va.astype(float)
        sw = float(np.sum(fa)) + 1e-12
        ma = float(np.sum(fa * a) / sw)
    if vb is None:
        mb = float(np.mean(b))
        fb = np.ones_like(b)
    else:
        fb = vb.astype(float)
        sw = float(np.sum(fb)) + 1e-12
        mb = float(np.sum(fb * b) / sw)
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


def _inpaint(R, mask):
    if not np.any(mask):
        return R.copy()
    valid = (~mask).astype(float)
    num = nd.gaussian_filter(np.where(mask, 0.0, R), 0.85, mode='nearest')
    den = nd.gaussian_filter(valid, 0.85, mode='nearest')
    fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)
    out = R.copy()
    out[mask] = fill[mask]
    return out


def _refine_translation(a, b, u, v, va=None, vb=None):
    n = a.shape[0]
    aa = nd.gaussian_filter(a, 0.55, mode='nearest')
    bb = nd.gaussian_filter(b, 0.55, mode='nearest')
    Y, X = np.mgrid[:n, :n].astype(float)
    win = _taper(n, min(12, max(4, n // 4)))
    ay, ax = np.gradient(aa)
    bgy, bgx = np.gradient(bb)

    if va is None:
        vae = np.ones((n, n), float)
    else:
        va0 = va.astype(bool)
        er = nd.binary_erosion(va0, iterations=1)
        if float(np.mean(er)) > 0.28:
            vae = er.astype(float)
        else:
            vae = va0.astype(float)

    if vb is None:
        vbe = np.ones((n, n), float)
    else:
        vb0 = vb.astype(bool)
        er = nd.binary_erosion(vb0, iterations=1)
        if float(np.mean(er)) > 0.28:
            vbe = er.astype(float)
        else:
            vbe = vb0.astype(float)

    for _ in range(5):
        xx = X + u
        yy = Y + v
        ins = (xx >= 2.0) & (xx <= n - 3.0) & (yy >= 2.0) & (yy <= n - 3.0)
        bw = nd.map_coordinates(bb, [yy, xx], order=3, mode='nearest')
        bx = nd.map_coordinates(bgx, [yy, xx], order=1, mode='nearest')
        by = nd.map_coordinates(bgy, [yy, xx], order=1, mode='nearest')
        vbw = nd.map_coordinates(vbe, [yy, xx], order=1, mode='nearest')
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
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


def _rigid_sym(P, Q, va=None, vb=None, init=None):
    if init is None:
        u0, v0, _ = _corr_shift(P, Q, 11, False, va, vb)
    else:
        u0, v0 = init
    sf = _corr_shift(Q, P, 11, False, vb, va)
    ur0, vr0 = sf[0], sf[1]
    uf, vf = _refine_translation(P, Q, u0, v0, va, vb)
    ur, vr = _refine_translation(Q, P, ur0, vr0, vb, va)
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    if (not np.isfinite(u)) or (not np.isfinite(v)):
        return float(u0), float(v0)
    return float(u), float(v)


def _band(R):
    return nd.gaussian_filter(R, 0.70, mode='nearest') - nd.gaussian_filter(R, 2.20, mode='nearest')


def _count_peaks(D):
    med = float(np.median(D))
    q15 = float(np.percentile(D, 15.0))
    sig = max((med - q15) / 1.036, 1e-6)
    M = (D == nd.maximum_filter(D, size=3, mode='nearest')) & (D > med + 3.2 * sig)
    M[:4, :] = False
    M[-4:, :] = False
    M[:, :4] = False
    M[:, -4:] = False
    return float(np.count_nonzero(M))


def _density(P, Q):
    d = 0.5 * (_count_peaks(_band(P)) + _count_peaks(_band(Q))) / 163.84
    return float(np.clip(d, 0.5, 14.0))


def _fill_grid(U, V, Qn, gu, gv):
    m = U.shape[0]
    valid = (Qn > 0.055) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 13.5)
    Uo, Vo = U.copy(), V.copy()
    if not np.any(valid):
        return np.full_like(U, gu), np.full_like(V, gv)
    XX, YY = np.meshgrid(CS, CS)
    xv, yv = XX[valid], YY[valid]
    uv, vv = U[valid], V[valid]
    wv = np.maximum(Qn[valid], 0.01) ** 2 + 1e-5
    for iy in range(m):
        for ix in range(m):
            if valid[iy, ix]:
                continue
            d2 = (xv - CS[ix]) ** 2 + (yv - CS[iy]) ** 2
            ww = wv / (d2 + 80.0)
            ss = float(np.sum(ww)) + 1e-12
            Uo[iy, ix] = float(np.sum(ww * uv) / ss)
            Vo[iy, ix] = float(np.sum(ww * vv) / ss)
    return Uo, Vo


def _grid_field(P, Q, dens):
    w = int(round(np.sqrt(1400.0 / (dens + 0.3))))
    w = int(np.clip(w, 24, 44))
    if w % 2:
        w += 1
    h = w // 2
    m = len(CS)
    U = np.zeros((m, m), float)
    V = np.zeros((m, m), float)
    Qn = np.zeros((m, m), float)
    for iy, cy in enumerate(CS):
        y0 = int(round(cy)) - h
        for ix, cx in enumerate(CS):
            x0 = int(round(cx)) - h
            pa = P[y0:y0 + w, x0:x0 + w]
            pb = Q[y0:y0 + w, x0:x0 + w]
            u, v, q = _corr_shift(pa, pb, 10, True)
            U[iy, ix] = u
            V[iy, ix] = v
            Qn[iy, ix] = q

    valid = (Qn > 0.055) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 13.5)

    for iy in range(m):
        for ix in range(m):
            if not valid[iy, ix] or Qn[iy, ix] > 0.16:
                continue
            ns = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    jy, jx = iy + dy, ix + dx
                    if 0 <= jy < m and 0 <= jx < m:
                        if valid[jy, jx] and Qn[jy, jx] > 0.075:
                            ns.append((U[jy, jx], V[jy, jx]))
            if len(ns) >= 2:
                mu = float(np.median([z[0] for z in ns]))
                mv = float(np.median([z[1] for z in ns]))
                if np.hypot(U[iy, ix] - mu, V[iy, ix] - mv) > 1.5:
                    valid[iy, ix] = False
    Qn2 = np.where(valid, Qn, 0.0)
    Uf, Vf = _fill_grid(U, V, Qn2, 0.0, 0.0)
    return Uf, Vf, Qn2


def _nonuniform(U, V, Qn, gu, gv, scale=1.0):
    valid = (Qn > 0.070) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 13.5)
    k = int(np.count_nonzero(valid))
    if k < 3:
        return False
    uu = U[valid]
    vv = V[valid]
    dev = np.hypot(uu - gu, vv - gv)
    med = float(np.median(dev))
    p75 = float(np.percentile(dev, 75.0))
    mx = float(np.max(dev))
    if p75 > 0.68 * scale and med > 0.22 * scale:
        return True
    if mx > 1.25 * scale and med > 0.26 * scale:
        return True
    if p75 > 0.90 * scale and mx > 1.05 * scale:
        return True
    spanu = float(np.percentile(uu, 85.0) - np.percentile(uu, 15.0))
    spanv = float(np.percentile(vv, 85.0) - np.percentile(vv, 15.0))
    if np.hypot(spanu, spanv) > 1.35 * scale and med > 0.18 * scale:
        return True
    return False


def _rough_nonuniform(P, Q, gu, gv, dens):
    w = int(round(np.sqrt(1100.0 / (dens + 0.5))))
    w = int(np.clip(w, 28, 40))
    if w % 2:
        w += 1
    h = w // 2
    pos = [(32, 32), (96, 32), (64, 64), (32, 96), (96, 96)]
    us = []
    vs = []
    qs = []
    for cx, cy in pos:
        y0 = cy - h
        x0 = cx - h
        u, v, q = _corr_shift(P[y0:y0 + w, x0:x0 + w], Q[y0:y0 + w, x0:x0 + w], 10, True)
        us.append(u)
        vs.append(v)
        qs.append(q)
    us = np.array(us)
    vs = np.array(vs)
    qs = np.array(qs)
    valid = (qs > 0.075) & (np.hypot(us, vs) < 13.5)
    if np.count_nonzero(valid) < 3:
        return False
    dev = np.hypot(us[valid] - gu, vs[valid] - gv)
    med = float(np.median(dev))
    p80 = float(np.percentile(dev, 80.0))
    mx = float(np.max(dev))
    if p80 > 0.95 and med > 0.32:
        return True
    if mx > 1.45 and med > 0.38:
        return True
    return False


def _eval_field(U, V, qx, qy, deriv=False):
    m = len(CS)
    qx = np.asarray(qx, float)
    qy = np.asarray(qy, float)
    tx = np.clip((qx - CS[0]) / STEP, 0.0, m - 1.0 - 1e-9)
    ty = np.clip((qy - CS[0]) / STEP, 0.0, m - 1.0 - 1e-9)
    ix = np.floor(tx).astype(int)
    iy = np.floor(ty).astype(int)
    fx = tx - ix
    fy = ty - iy
    u00 = U[iy, ix]
    u01 = U[iy, ix + 1]
    u10 = U[iy + 1, ix]
    u11 = U[iy + 1, ix + 1]
    v00 = V[iy, ix]
    v01 = V[iy, ix + 1]
    v10 = V[iy + 1, ix]
    v11 = V[iy + 1, ix + 1]
    Uv = (1.0 - fy) * ((1.0 - fx) * u00 + fx * u01) + fy * ((1.0 - fx) * u10 + fx * u11)
    Vv = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11)
    if not deriv:
        return Uv, Vv
    Ux = ((1.0 - fy) * (u01 - u00) + fy * (u11 - u10)) / STEP
    Uy = ((1.0 - fx) * (u10 - u00) + fx * (u11 - u01)) / STEP
    Vx = ((1.0 - fy) * (v01 - v00) + fy * (v11 - v10)) / STEP
    Vy = ((1.0 - fx) * (v10 - v00) + fx * (v11 - v01)) / STEP
    return Uv, Vv, Ux, Uy, Vx, Vy


def _central_compose(P, Q, U, V, sigma_s):
    n = 128
    sig = float(np.clip(sigma_s, 10.5, 24.0))
    rad = int(np.clip(2.65 * sig + 4.0, 26, 58))
    y0 = max(0, int(round(CEN - rad)))
    y1 = min(n, int(round(CEN + rad)) + 1)
    x0 = max(0, int(round(CEN - rad)))
    x1 = min(n, int(round(CEN + rad)) + 1)
    Y, X = np.mgrid[y0:y1, x0:x1].astype(float)
    S = max(12.0, sig)
    xb = (X - CEN) / S
    yb = (Y - CEN) / S
    Phi = np.stack([np.ones_like(xb), xb, yb, xb * xb, xb * yb, yb * yb], axis=-1)
    PhiF = Phi.reshape(-1, 6)
    Npix = PhiF.shape[0]
    spatial = np.exp(-((X - CEN) ** 2 + (Y - CEN) ** 2) / (2.0 * sig * sig))
    cx = np.zeros(6, float)
    cy = np.zeros(6, float)

    for sg, its in ((1.5, 4), (0.8, 5), (0.42, 6)):
        a = nd.gaussian_filter(P, sg, mode='nearest')
        b = nd.gaussian_filter(Q, sg, mode='nearest')
        ay, ax = np.gradient(a)
        bgy, bgx = np.gradient(b)
        ac = a[y0:y1, x0:x1]
        axc = ax[y0:y1, x0:x1]
        ayc = ay[y0:y1, x0:x1]

        for _ in range(its):
            dx = (PhiF @ cx).reshape(X.shape)
            dy = (PhiF @ cy).reshape(X.shape)
            qx = X + dx
            qy = Y + dy
            U0, V0, Ux, Uy, Vx, Vy = _eval_field(U, V, qx, qy, True)
            Tx = U0 + dx
            Ty = V0 + dy
            sx = X + Tx
            sy = Y + Ty
            ins = (sx >= 1.8) & (sx <= n - 2.8) & (sy >= 1.8) & (sy <= n - 2.8)
            bw = nd.map_coordinates(b, [sy, sx], order=3, mode='nearest')
            bxs = nd.map_coordinates(bgx, [sy, sx], order=1, mode='nearest')
            bys = nd.map_coordinates(bgy, [sy, sx], order=1, mode='nearest')
            gx = 0.5 * (axc + bxs)
            gy = 0.5 * (ayc + bys)
            r = bw - ac
            base = spatial * ins
            g2 = gx * gx + gy * gy
            den = float(np.sum(base * g2))
            if den < 1e-14:
                break
            sc = np.sqrt(float(np.sum(base * g2 * r * r)) / den) + 1e-6
            rob = 1.0 / (1.0 + (r / (2.5 * sc)) ** 2)
            w = (base * rob).ravel()
            gf = gx.ravel()
            hf = gy.ravel()
            rxf = (1.0 + Ux).ravel()
            vxf = Vx.ravel()
            uyf = Uy.ravel()
            ryf = (1.0 + Vy).ravel()
            gdx = gf * rxf + hf * vxf
            gdy = gf * uyf + hf * ryf
            J = np.empty((Npix, 12), float)
            J[:, :6] = PhiF * gdx[:, None]
            J[:, 6:] = PhiF * gdy[:, None]
            sw = np.sqrt(np.maximum(w, 0.0))
            Jw = J * sw[:, None]
            H = Jw.T @ Jw
            rhs = J.T @ (w * r.ravel())
            tr = float(np.trace(H)) / 12.0 + 1e-12
            fac = np.array([1e-9, 1e-5, 1e-5, 2.5e-4, 2.5e-4, 2.5e-4], float)
            R = np.zeros((12, 12), float)
            dr = np.concatenate([fac, fac]) * tr
            R[np.diag_indices(12)] = dr + 1e-8 * tr
            theta = np.concatenate([cx, cy])
            H = H + R
            rhs_tot = rhs + R @ theta
            try:
                dp = -np.linalg.solve(H, rhs_tot)
            except Exception:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[:6] = np.clip(dp[:6], [-0.8, -1.4, -1.4, -1.0, -1.0, -1.0],
                             [0.8, 1.4, 1.4, 1.0, 1.0, 1.0])
            dp[6:] = np.clip(dp[6:], [-0.8, -1.4, -1.4, -1.0, -1.0, -1.0],
                             [0.8, 1.4, 1.4, 1.0, 1.0, 1.0])
            cx += dp[:6]
            cy += dp[6:]
            cx[0] = float(np.clip(cx[0], -12.0, 12.0))
            cy[0] = float(np.clip(cy[0], -12.0, 12.0))
            if float(np.max(np.abs(dp))) < 3e-3:
                break

    Yc, Xc = np.mgrid[59:69, 59:69].astype(float)
    xb = (Xc - CEN) / S
    yb = (Yc - CEN) / S
    Pc = np.stack([np.ones_like(xb), xb, yb, xb * xb, xb * yb, yb * yb], axis=-1).reshape(-1, 6)
    dx = (Pc @ cx).reshape(Xc.shape)
    dy = (Pc @ cy).reshape(Xc.shape)
    Uc, Vc = _eval_field(U, V, Xc + dx, Yc + dy, False)
    Tx = Uc + dx
    Ty = Vc + dy
    return float(np.mean(Tx)), float(np.mean(Ty))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    nA = int(np.count_nonzero(A == G))
    nB = int(np.count_nonzero(B == G))
    if nA > 400 and nB > 400:
        va = (A != G)
        vb = (B != G)
        Pi = _inpaint(P, ~va)
        Qi = _inpaint(Q, ~vb)
        return _rigid_sym(Pi, Qi, va, vb)

    gu, gv, gq = _corr_shift(P, Q, 11, False)
    dens = _density(P, Q)
    speed = float(np.hypot(gu, gv))

    if speed <= 3.0:
        if not _rough_nonuniform(P, Q, gu, gv, dens):
            return _rigid_sym(P, Q, None, None, (gu, gv))
        U, V, Qn = _grid_field(P, Q, dens)
        if not _nonuniform(U, V, Qn, gu, gv, 1.30):
            return _rigid_sym(P, Q, None, None, (gu, gv))
    else:
        U, V, Qn = _grid_field(P, Q, dens)
        if not _nonuniform(U, V, Qn, gu, gv, 0.95):
            return _rigid_sym(P, Q, None, None, (gu, gv))

    sigma_s = float(np.clip(np.sqrt(1200.0 / (np.pi * dens + 1e-9)), 10.5, 24.0))
    try:
        u, v = _central_compose(P, Q, U, V, sigma_s)
    except Exception:
        u, v = np.nan, np.nan

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
        Uc, Vc = _eval_field(U, V, np.array([CEN]), np.array([CEN]), False)
        u = float(Uc[0])
        v = float(Vc[0])
        if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
            return _rigid_sym(P, Q, None, None, (gu, gv))
    return float(u), float(v)
