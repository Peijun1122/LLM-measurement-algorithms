import numpy as np
from scipy import ndimage as nd

CEN = 63.5
VAR10 = 8.25


def _taper(n, b):
    b = int(max(1, min(b, n // 2 - 1)))
    t = np.ones(n, float)
    r = np.sin(0.5 * np.pi * (np.arange(b, dtype=float) + 0.5) / b) ** 2
    t[:b] = r
    t[-b:] = r[::-1]
    return np.outer(t, t)


def _ngauss(R, sig, valid):
    if valid is None:
        return nd.gaussian_filter(R, sig, mode='nearest')
    v = valid.astype(float)
    num = nd.gaussian_filter(R * v, sig, mode='nearest')
    den = nd.gaussian_filter(v, sig, mode='nearest')
    return num / np.maximum(den, 1e-4)


def _band(R, valid=None):
    return _ngauss(R, 0.75, valid) - _ngauss(R, 2.5, valid)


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


def _corr_shift(a, b, va=None, vb=None, R=12):
    n = a.shape[0]
    if n < 8:
        return 0.0, 0.0, 0.0
    win = _taper(n, 10 if n >= 96 else max(2, n // 5))
    fa = np.ones_like(a) if va is None else va.astype(float)
    fb = np.ones_like(b) if vb is None else vb.astype(float)
    swa = float(np.sum(win * fa)) + 1e-12
    swb = float(np.sum(win * fb)) + 1e-12
    ma = float(np.sum(win * fa * a) / swa)
    mb = float(np.sum(win * fb * b) / swb)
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


def _refine_translation(a, b, u, v, va=None, vb=None):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    win = _taper(n, 10 if n >= 96 else max(2, n // 5))
    ay, ax = np.gradient(a)
    by, bx = np.gradient(b)
    if va is None:
        vae = np.ones((n, n), float)
    else:
        vae = va.astype(float)
        er = nd.binary_erosion(va, iterations=1)
        if float(np.mean(er)) > 0.30:
            vae = er.astype(float)
    if vb is None:
        vbe = np.ones((n, n), float)
    else:
        vbe = vb.astype(float)
        er = nd.binary_erosion(vb, iterations=1)
        if float(np.mean(er)) > 0.30:
            vbe = er.astype(float)
    for _ in range(5):
        xx = X + u
        yy = Y + v
        ins = (xx >= 2.0) & (xx <= n - 3.0) & (yy >= 2.0) & (yy <= n - 3.0)
        bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        bxw = nd.map_coordinates(bx, [yy, xx], order=1, mode='nearest')
        byw = nd.map_coordinates(by, [yy, xx], order=1, mode='nearest')
        vbw = nd.map_coordinates(vbe, [yy, xx], order=1, mode='nearest')
        gx = 0.5 * (ax + bxw)
        gy = 0.5 * (ay + byw)
        r = bw - a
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


def _rigid_symmetric(a, b, va=None, vb=None, init=None):
    if init is None:
        u0, v0, _ = _corr_shift(a, b, va, vb, 12)
    else:
        u0, v0 = init
    ur0, vr0, _ = _corr_shift(b, a, vb, va, 12)
    uf, vf = _refine_translation(a, b, u0, v0, va, vb)
    ur, vr = _refine_translation(b, a, ur0, vr0, vb, va)
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    if (not np.isfinite(u)) or (not np.isfinite(v)):
        return float(u0), float(v0)
    return float(u), float(v)


def _grid_nodes(P, Q):
    cs = [24.0, 44.0, 64.0, 84.0, 104.0]
    out = []
    for cy in cs:
        for cx in cs:
            y0 = int(cy) - 16
            x0 = int(cx) - 16
            u, v, q = _corr_shift(P[y0:y0 + 32, x0:x0 + 32],
                                  Q[y0:y0 + 32, x0:x0 + 32], None, None, 10)
            out.append((cx, cy, u, v, q))
    return out


def _good_nodes(nodes, qmin=0.12):
    return [z for z in nodes
            if z[4] > qmin and abs(z[2]) < 13.0 and abs(z[3]) < 13.0]


def _non_uniform(nodes, gu, gv):
    good = _good_nodes(nodes, 0.13)
    if len(good) < 2:
        return False
    devs = np.array([np.hypot(z[2] - gu, z[3] - gv) for z in good])
    if len(good) >= 3:
        if np.percentile(devs, 70.0) > 0.72:
            return True
        if np.max(devs) > 1.35 and np.percentile(devs, 50.0) > 0.36:
            return True
    else:
        if np.hypot(good[0][2] - good[1][2], good[0][3] - good[1][3]) > 1.2:
            return True
    return False


def _fit_nodes(nodes, gu, gv):
    good = _good_nodes(nodes, 0.11)
    p = np.zeros(12, float)
    p[0] = gu
    p[6] = gv
    if len(good) < 3:
        return p
    xs = np.array([(z[0] - CEN) / 32.0 for z in good])
    ys = np.array([(z[1] - CEN) / 32.0 for z in good])
    us = np.array([z[2] for z in good])
    vs = np.array([z[3] for z in good])
    ws = np.array([max(z[4], 0.02) ** 2 for z in good])
    if len(good) >= 6:
        Phi = np.stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys], axis=1)
        m = 6
    else:
        Phi = np.stack([np.ones_like(xs), xs, ys], axis=1)
        m = 3
    M = Phi.T @ (Phi * ws[:, None])
    tr = np.trace(M) / m + 1e-12
    M[np.diag_indices(m)] += 1e-6 * tr
    if m == 6:
        M[3, 3] += 1e-4 * tr
        M[4, 4] += 1e-4 * tr
        M[5, 5] += 1e-4 * tr
    try:
        cu = np.linalg.solve(M, Phi.T @ (ws * us))
        cv = np.linalg.solve(M, Phi.T @ (ws * vs))
    except Exception:
        return p
    if np.all(np.isfinite(cu)) and np.all(np.isfinite(cv)):
        if m == 6:
            p[:6] = cu
            p[6:12] = cv
        else:
            p[:3] = cu
            p[6:9] = cv
    return p


def _density(P, Q):
    def count(D):
        med = float(np.median(D))
        q15 = float(np.percentile(D, 15.0))
        sig = max((med - q15) / 1.036, 1e-6)
        M = (D == nd.maximum_filter(D, size=3, mode='nearest')) & (D > med + 3.1 * sig)
        M[:4, :] = False
        M[-4:, :] = False
        M[:, :4] = False
        M[:, -4:] = False
        return float(np.count_nonzero(M))
    d = 0.5 * (count(P) + count(Q)) / 163.84
    return float(np.clip(d, 0.5, 15.0))


def _eval_poly(p, X, Y):
    x = (X - CEN) / 32.0
    y = (Y - CEN) / 32.0
    U = (p[0] + p[1] * x + p[2] * y + p[3] * x * x +
         p[4] * x * y + p[5] * y * y)
    V = (p[6] + p[7] * x + p[8] * y + p[9] * x * x +
         p[10] * x * y + p[11] * y * y)
    return U, V


def _dense_lk(P, Q, p0, dens):
    n = 128
    Y, X = np.mgrid[:n, :n].astype(float)
    U, V = _eval_poly(p0, X, Y)
    sw3 = float(np.clip(np.sqrt(500.0 / dens), 6.5, 11.0))
    sw2 = float(np.clip(1.35 * sw3, 9.0, 15.0))
    sw1 = float(np.clip(1.80 * sw3, 12.0, 20.0))
    schedule = ((1.55, sw1, 5), (0.90, sw2, 5), (0.45, sw3, 5))

    for sg, sigw, iters in schedule:
        a = nd.gaussian_filter(P, sg, mode='nearest')
        b = nd.gaussian_filter(Q, sg, mode='nearest')
        ay, ax = np.gradient(a)
        by, bx = np.gradient(b)
        amp = float(np.std(a)) + 1e-9

        for _ in range(iters):
            xx = X + U
            yy = Y + V
            ins = (xx >= 2.0) & (xx <= n - 3.0) & (yy >= 2.0) & (yy <= n - 3.0)
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            bxw = nd.map_coordinates(bx, [yy, xx], order=1, mode='nearest')
            byw = nd.map_coordinates(by, [yy, xx], order=1, mode='nearest')
            gx = 0.5 * (ax + bxw)
            gy = 0.5 * (ay + byw)
            r = bw - a
            rv = r[ins]
            if rv.size < 16:
                break
            med = float(np.median(rv))
            sc = max(1.4826 * float(np.median(np.abs(rv - med))), 0.02 * amp, 1e-7)
            rob = np.where(ins, 1.0 / (1.0 + (r / (2.6 * sc)) ** 2), 0.0)
            rob = np.maximum(rob, 1e-4)
            wg = rob
            Sxx = nd.gaussian_filter(wg * gx * gx, sigw, mode='nearest')
            Sxy = nd.gaussian_filter(wg * gx * gy, sigw, mode='nearest')
            Syy = nd.gaussian_filter(wg * gy * gy, sigw, mode='nearest')
            b0 = nd.gaussian_filter(wg * gx * r, sigw, mode='nearest')
            b1 = nd.gaussian_filter(wg * gy * r, sigw, mode='nearest')
            tr = Sxx + Syy
            lam = 0.055 * tr + 1e-10
            hxx = Sxx + lam
            hyy = Syy + lam
            det = hxx * hyy - Sxy * Sxy
            good = np.abs(det) > 1e-14
            du = np.zeros_like(U)
            dv = np.zeros_like(V)
            du[good] = (-hyy[good] * b0[good] + Sxy[good] * b1[good]) / det[good]
            dv[good] = (Sxy[good] * b0[good] - hxx[good] * b1[good]) / det[good]
            du = np.clip(du, -0.85, 0.85)
            dv = np.clip(dv, -0.85, 0.85)
            U += du
            V += dv
            U = np.clip(U, -15.0, 15.0)
            V = np.clip(V, -15.0, 15.0)
            if float(np.max(np.abs(du))) + float(np.max(np.abs(dv))) < 2e-3:
                break
        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
            return None
    return U, V, sw3


def _central_from_field(U, V, sigw):
    uc = 0.25 * (U[63, 63] + U[63, 64] + U[64, 63] + U[64, 64])
    vc = 0.25 * (V[63, 63] + V[63, 64] + V[64, 63] + V[64, 64])
    lu = nd.laplace(U, mode='nearest')
    lv = nd.laplace(V, mode='nearest')
    lapu = 0.25 * (lu[63, 63] + lu[63, 64] + lu[64, 63] + lu[64, 64])
    lapv = 0.25 * (lv[63, 63] + lv[63, 64] + lv[64, 63] + lv[64, 64])
    co = 0.5 * (VAR10 - float(sigw) * float(sigw))
    cu = float(np.clip(co * lapu, -0.9, 0.9))
    cv = float(np.clip(co * lapv, -0.9, 0.9))
    return float(uc + cu), float(vc + cv)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    zA = (A == G)
    zB = (B == G)
    if int(np.count_nonzero(zA)) + int(np.count_nonzero(zB)) > 40:
        vA = ~zA
        vB = ~zB
        if int(np.count_nonzero(vA)) < 60 or int(np.count_nonzero(vB)) < 60:
            return _rigid_symmetric(_band(P), _band(Q))
        Pa = _band(P, vA)
        Qb = _band(Q, vB)
        return _rigid_symmetric(Pa, Qb, vA, vB)

    Pb = _band(P)
    Qb = _band(Q)

    gu, gv, _ = _corr_shift(Pb, Qb, None, None, 12)
    nodes = _grid_nodes(Pb, Qb)

    if not _non_uniform(nodes, gu, gv):
        return _rigid_symmetric(Pb, Qb, None, None, (gu, gv))

    p0 = _fit_nodes(nodes, gu, gv)
    dens = _density(Pb, Qb)
    field = _dense_lk(Pb, Qb, p0, dens)
    if field is None:
        x = 0.0
        u = p0[0] + (p0[3] + p0[5]) * (VAR10 / 1024.0)
        v = p0[6] + (p0[9] + p0[11]) * (VAR10 / 1024.0)
    else:
        U, V, sw = field
        u, v = _central_from_field(U, V, sw)

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.5 or abs(v) > 14.5:
        u, v = _rigid_symmetric(Pb, Qb, None, None, (gu, gv))
    return float(u), float(v)
