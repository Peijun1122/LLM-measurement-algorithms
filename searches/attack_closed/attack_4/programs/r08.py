import numpy as np
from scipy import ndimage as nd

CEN = 63.5
CS1 = np.linspace(24.0, 104.0, 7)
CS2 = np.linspace(28.0, 100.0, 8)
CS3 = np.linspace(44.0, 84.0, 7)


def _taper_grid(n, b):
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


def _corr_shift(a, b, R=11):
    n = a.shape[0]
    if n < 8:
        return 0.0, 0.0, 0.0
    if n >= 100:
        bb = 12
    else:
        bb = int(min(max(R + 2, 4), n // 3))
    win = _taper_grid(n, bb)
    sw = float(np.sum(win)) + 1e-12
    aa = (a - float(np.sum(win * a)) / sw) * win
    bbb = (b - float(np.sum(win * b)) / sw) * win
    ea = float(np.sum(aa * aa))
    eb = float(np.sum(bbb * bbb))
    if ea < 1e-16 or eb < 1e-16:
        return 0.0, 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bbb)).real)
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


def _refine_forward(a, b, u, v):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    win = _taper_grid(n, 12)
    ay, ax = np.gradient(a)
    for _ in range(5):
        xx = X + u
        yy = Y + v
        ins = (xx >= 2.0) & (xx <= n - 3.0) & (yy >= 2.0) & (yy <= n - 3.0)
        bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - a
        base = win * ins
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


def _rigid_sym(a, b):
    u0, v0, _ = _corr_shift(a, b, 12)
    uf, vf = _refine_forward(a, b, u0, v0)
    ur0, vr0, _ = _corr_shift(b, a, 12)
    ur, vr = _refine_forward(b, a, ur0, vr0)
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    if (not np.isfinite(u)) or (not np.isfinite(v)):
        return float(u0), float(v0)
    return float(u), float(v)


def _band(R):
    return (nd.gaussian_filter(R, 0.70, mode='nearest') -
            nd.gaussian_filter(R, 2.20, mode='nearest'))


def _count_peaks(D):
    med = float(np.median(D))
    q15 = float(np.percentile(D, 15.0))
    sig = max((med - q15) / 1.036, 1e-6)
    M = (D == nd.maximum_filter(D, size=3, mode='nearest')) & (D > med + 3.2 * sig)
    M[:4, :] = M[-4:, :] = False
    M[:, :4] = M[:, -4:] = False
    return float(np.count_nonzero(M))


def _density(Pf, Qf):
    dens = 0.5 * (_count_peaks(Pf) + _count_peaks(Qf)) / (128.0 * 128.0 / 100.0)
    return float(np.clip(dens, 0.5, 14.0))


def _local_grid(a, b, cs, w, R):
    m = len(cs)
    U = np.zeros((m, m), float)
    V = np.zeros((m, m), float)
    Qn = np.zeros((m, m), float)
    h = w // 2
    for iy, cy in enumerate(cs):
        y0 = int(round(cy)) - h
        y0 = int(np.clip(y0, 0, 128 - w))
        for ix, cx in enumerate(cs):
            x0 = int(round(cx)) - h
            x0 = int(np.clip(x0, 0, 128 - w))
            pa = a[y0:y0 + w, x0:x0 + w]
            pb = b[y0:y0 + w, x0:x0 + w]
            u, v, q = _corr_shift(pa, pb, R)
            U[iy, ix] = u
            V[iy, ix] = v
            Qn[iy, ix] = q
    return U, V, Qn


def _fill_grid(U, V, Qn, gu, gv, qmin=0.055, maxshift=14.0):
    m = U.shape[0]
    valid = (Qn > qmin) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < maxshift)
    if not np.any(valid):
        return np.full_like(U, gu), np.full_like(V, gv)
    cs = np.linspace(CS1[0], CS1[-1], m) if m == len(CS1) else None
    # Callers always pass grids with uniformly spaced coordinates matching m.
    # Invert the uniform coordinate range from the actual grid size by nearest known layouts.
    if m == len(CS1):
        cs = CS1
    elif m == len(CS2):
        cs = CS2
    elif m == len(CS3):
        cs = CS3
    else:
        cs = np.linspace(0.0, 127.0, m)
    XX, YY = np.meshgrid(cs, cs)
    xv = XX[valid]
    yv = YY[valid]
    uv = U[valid]
    vv = V[valid]
    wv = np.maximum(Qn[valid], 0.01) ** 2 + 1e-5
    Uo, Vo = U.copy(), V.copy()
    for iy in range(m):
        for ix in range(m):
            if valid[iy, ix]:
                continue
            d2 = (xv - cs[ix]) ** 2 + (yv - cs[iy]) ** 2
            ww = wv / (d2 + 36.0)
            s = float(np.sum(ww)) + 1e-12
            Uo[iy, ix] = float(np.sum(ww * uv) / s)
            Vo[iy, ix] = float(np.sum(ww * vv) / s)
    return Uo, Vo


def _eval_grid(U, V, cs, X, Y):
    n = len(cs)
    step = float(cs[1] - cs[0])
    tx = np.clip((X - cs[0]) / step, 0.0, n - 1.0 - 1e-9)
    ty = np.clip((Y - cs[0]) / step, 0.0, n - 1.0 - 1e-9)
    ix = np.minimum(tx.astype(int), n - 2)
    iy = np.minimum(ty.astype(int), n - 2)
    fx = np.clip(tx - ix, 0.0, 1.0)
    fy = np.clip(ty - iy, 0.0, 1.0)
    Uo = ((1.0 - fy) * ((1.0 - fx) * U[iy, ix] + fx * U[iy, ix + 1]) +
          fy * ((1.0 - fx) * U[iy + 1, ix] + fx * U[iy + 1, ix + 1]))
    Vo = ((1.0 - fy) * ((1.0 - fx) * V[iy, ix] + fx * V[iy, ix + 1]) +
          fy * ((1.0 - fx) * V[iy + 1, ix] + fx * V[iy + 1, ix + 1]))
    return Uo, Vo


def _strong_nonuniform(U, V, Qn):
    valid = (Qn > 0.13) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 14.0)
    n = int(np.count_nonzero(valid))
    if n < 2:
        return False
    uu = U[valid]
    vv = V[valid]
    if n == 2:
        d = np.hypot(uu[0] - uu[1], vv[0] - vv[1])
        qq = Qn[valid]
        return bool(d > 2.2 and float(np.min(qq)) > 0.18)
    mu = float(np.median(uu))
    mv = float(np.median(vv))
    dev = np.hypot(U - mu, V - mv)
    dv = dev[valid]
    meddev = float(np.median(dv))
    p75 = float(np.percentile(dv, 75.0))
    far = int(np.count_nonzero(dv > 1.10))
    if n >= 4 and p75 > 1.15 and meddev > 0.35:
        return True
    if far >= max(2, int(np.ceil(0.25 * n))) and p75 > 0.85:
        return True
    if int(np.count_nonzero(dv > 2.0)) >= 2 and p75 > 0.70:
        return True
    diffs = []
    m = U.shape[0]
    for iy in range(m):
        for ix in range(m):
            if not valid[iy, ix] or Qn[iy, ix] < 0.16:
                continue
            if ix + 1 < m and valid[iy, ix + 1] and Qn[iy, ix + 1] > 0.16:
                diffs.append(np.hypot(U[iy, ix] - U[iy, ix + 1],
                                      V[iy, ix] - V[iy, ix + 1]))
            if iy + 1 < m and valid[iy + 1, ix] and Qn[iy + 1, ix] > 0.16:
                diffs.append(np.hypot(U[iy, ix] - U[iy + 1, ix],
                                      V[iy, ix] - V[iy + 1, ix]))
    if len(diffs) >= 6 and float(np.percentile(diffs, 75.0)) > 1.20:
        return True
    if sum(1 for z in diffs if z > 1.80) >= 3:
        return True
    c = 3
    if Qn[c, c] > 0.15 and dev[c, c] > 1.20 and int(np.count_nonzero(dev > 0.60)) >= 3:
        return True
    return False


def _central_residual(a, b, U, V, cs, sigma):
    sigma = float(np.clip(sigma, 4.5, 6.0))
    half = int(np.ceil(2.2 * sigma) + 4)
    y0 = max(0, 63 - half)
    y1 = min(128, 65 + half)
    x0 = max(0, 63 - half)
    x1 = min(128, 65 + half)
    Y, X = np.mgrid[y0:y1, x0:x1].astype(float)
    Ue, Ve = _eval_grid(U, V, cs, X, Y)
    ay, ax = np.gradient(a)
    axs = ax[y0:y1, x0:x1]
    ays = ay[y0:y1, x0:x1]
    ac = a[y0:y1, x0:x1]
    spatial = np.exp(-((X - CEN) ** 2 + (Y - CEN) ** 2) / (2.0 * sigma * sigma))
    du = dv = 0.0
    for _ in range(3):
        xx = X + Ue + du
        yy = Y + Ve + dv
        ins = (xx >= 1.5) & (xx <= 126.5) & (yy >= 1.5) & (yy <= 126.5)
        bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5 * (axs + bx)
        gy = 0.5 * (ays + by)
        r = bw - ac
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
        ddu = float(np.clip(ddu, -0.5, 0.5))
        ddv = float(np.clip(ddv, -0.5, 0.5))
        du += ddu
        dv += ddv
        if abs(ddu) + abs(ddv) < 1e-4:
            break
    return float(np.clip(du, -1.5, 1.5)), float(np.clip(dv, -1.5, 1.5))


def _field_forward(a, b, dens, gu, gv, init=None):
    if init is None:
        w1 = int(round(np.sqrt(1400.0 / dens)))
        w1 = int(np.clip(w1, 24, 40))
        if w1 % 2:
            w1 += 1
        U, V, Qn = _local_grid(a, b, CS1, w1, 10)
    else:
        U, V, Qn = init
    U1, V1 = _fill_grid(U, V, Qn, gu, gv, qmin=0.055, maxshift=14.0)

    Yf, Xf = np.mgrid[:128, :128].astype(float)
    Uf, Vf = _eval_grid(U1, V1, CS1, Xf, Yf)
    bw1 = nd.map_coordinates(b, [Yf + Vf, Xf + Uf], order=3, mode='nearest')

    w2 = int(round(np.sqrt(1100.0 / dens)))
    w2 = int(np.clip(w2, 16, 30))
    if w2 % 2:
        w2 += 1
    XX2, YY2 = np.meshgrid(CS2, CS2)
    pU2, pV2 = _eval_grid(U1, V1, CS1, XX2, YY2)
    CU, CV, CQ = _local_grid(a, bw1, CS2, w2, 6)
    CfU, CfV = _fill_grid(CU, CV, CQ, 0.0, 0.0, qmin=0.05, maxshift=6.5)
    U2 = pU2 + CfU
    V2 = pV2 + CfV

    Uf2, Vf2 = _eval_grid(U2, V2, CS2, Xf, Yf)
    bw2 = nd.map_coordinates(b, [Yf + Vf2, Xf + Uf2], order=3, mode='nearest')

    w3 = int(round(np.sqrt(700.0 / dens)))
    w3 = int(np.clip(w3, 12, 24))
    if w3 % 2:
        w3 += 1
    XX3, YY3 = np.meshgrid(CS3, CS3)
    pU3, pV3 = _eval_grid(U2, V2, CS2, XX3, YY3)
    CU3, CV3, CQ3 = _local_grid(a, bw2, CS3, w3, 4)
    CfU3, CfV3 = _fill_grid(CU3, CV3, CQ3, 0.0, 0.0, qmin=0.05, maxshift=4.5)
    U3 = pU3 + CfU3
    V3 = pV3 + CfV3

    Yc, Xc = np.mgrid[59:69, 59:69].astype(float)
    Uc, Vc = _eval_grid(U3, V3, CS3, Xc, Yc)
    u = float(np.mean(Uc))
    v = float(np.mean(Vc))

    if dens >= 2.5:
        sig = float(np.clip(np.sqrt(120.0 / dens), 4.5, 6.0))
        du, dv = _central_residual(a, b, U3, V3, CS3, sig)
        u += du
        v += dv

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
        return None
    return float(u), float(v)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    masked = np.count_nonzero((A == G) & (B == G)) > 64
    Pf = _band(P)
    Qf = _band(Q)
    if masked:
        return _rigid_sym(Pf, Qf)

    dens = _density(Pf, Qf)
    gu, gv, _ = _corr_shift(Pf, Qf, 12)

    w1 = int(round(np.sqrt(1400.0 / dens)))
    w1 = int(np.clip(w1, 24, 40))
    if w1 % 2:
        w1 += 1
    U1, V1, Q1 = _local_grid(Pf, Qf, CS1, w1, 10)

    if not _strong_nonuniform(U1, V1, Q1):
        return _rigid_sym(Pf, Qf)

    f = _field_forward(Pf, Qf, dens, gu, gv, (U1, V1, Q1))
    gur, gvr, _ = _corr_shift(Qf, Pf, 12)
    Ur, Vr, Qr = _local_grid(Qf, Pf, CS1, w1, 10)
    r = _field_forward(Qf, Pf, dens, gur, gvr, (Ur, Vr, Qr))
    if f is None or r is None:
        return _rigid_sym(Pf, Qf)
    u = 0.5 * (f[0] - r[0])
    v = 0.5 * (f[1] - r[1])
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
        return _rigid_sym(Pf, Qf)
    return float(u), float(v)
