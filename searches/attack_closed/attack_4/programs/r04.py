import numpy as np
from scipy import ndimage as nd

CS = np.array([24.0, 40.0, 56.0, 72.0, 88.0, 104.0], float)
SP = 16.0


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
    w = np.outer(np.hanning(n), np.hanning(n))
    aa = (a - float(np.mean(a))) * w
    bb = (b - float(np.mean(b))) * w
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


def _taper(n, b=7):
    t = np.ones(n, float)
    r = np.sin(0.5 * np.pi * (np.arange(b, dtype=float) + 0.5) / b) ** 2
    t[:b] = r
    t[-b:] = r[::-1]
    return np.outer(t, t)


def _refine_translation(a, b, u, v):
    n = a.shape[0]
    aa = nd.gaussian_filter(a, 0.55)
    bb = nd.gaussian_filter(b, 0.55)
    Y, X = np.mgrid[:n, :n].astype(float)
    win = _taper(n)
    ay, ax = np.gradient(aa)
    for _ in range(5):
        xx = X + u
        yy = Y + v
        ins = (xx >= 1.5) & (xx <= n - 2.5) & (yy >= 1.5) & (yy <= n - 2.5)
        bw = nd.map_coordinates(bb, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - aa
        ww = win * ins
        g2 = gx * gx + gy * gy
        den = float(np.sum(ww * g2))
        if den < 1e-14:
            break
        sc = np.sqrt(float(np.sum(ww * g2 * r * r)) / den) + 1e-6
        ww = ww / (1.0 + (r / (2.5 * sc)) ** 2)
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


def _symmetric_rigid(P, Q):
    u0, v0, _ = _corr_shift(P, Q, 11)
    uf, vf = _refine_translation(P, Q, u0, v0)
    ur0, vr0, _ = _corr_shift(Q, P, 11)
    ur, vr = _refine_translation(Q, P, ur0, vr0)
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)
    return float(u), float(v)


def _density(P, Q):
    S = nd.gaussian_filter(0.5 * (P + Q), 0.7)
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-6
    M = (S == nd.maximum_filter(S, size=3, mode='nearest')) & (S > med + 3.2 * sig)
    M[:5, :] = M[-5:, :] = False
    M[:, :5] = M[:, -5:] = False
    dens = float(np.count_nonzero(M)) / (128.0 * 128.0 / 100.0)
    return float(np.clip(dens, 0.5, 16.0))


def _grid(P, Q, dens, gu, gv):
    w = int(round(np.sqrt(1400.0 / (dens + 0.5))))
    w = int(np.clip(w, 24, 42))
    if w % 2:
        w += 1
    m = len(CS)
    U = np.zeros((m, m), float)
    V = np.zeros((m, m), float)
    Qn = np.zeros((m, m), float)
    h = w // 2
    for iy, cy in enumerate(CS):
        y0 = int(round(cy)) - h
        for ix, cx in enumerate(CS):
            x0 = int(round(cx)) - h
            u, v, q = _corr_shift(P[y0:y0 + w, x0:x0 + w],
                                  Q[y0:y0 + w, x0:x0 + w], 10)
            U[iy, ix] = u
            V[iy, ix] = v
            Qn[iy, ix] = q
    valid = (Qn > 0.09) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 11.5)
    if np.count_nonzero(valid) == 0:
        return np.full_like(U, gu), np.full_like(V, gv), Qn, valid
    XX, YY = np.meshgrid(CS, CS)
    xv, yv = XX[valid], YY[valid]
    uv, vv = U[valid], V[valid]
    wv = Qn[valid] ** 2 + 1e-4
    Uo, Vo = U.copy(), V.copy()
    for iy in range(m):
        for ix in range(m):
            if not valid[iy, ix]:
                d2 = (xv - CS[ix]) ** 2 + (yv - CS[iy]) ** 2
                ww = wv / (d2 + 9.0)
                s = float(np.sum(ww)) + 1e-12
                Uo[iy, ix] = float(np.sum(ww * uv) / s)
                Vo[iy, ix] = float(np.sum(ww * vv) / s)
    return Uo, Vo, Qn, valid


def _non_uniform(U, V, Qn, valid, gu, gv):
    good = valid & (Qn > 0.12) & (np.hypot(U, V) < 12.0)
    k = int(np.count_nonzero(good))
    if k < 3:
        return False
    uu, vv, qq = U[good], V[good], Qn[good]
    dev = np.hypot(uu - gu, vv - gv)
    qmed = float(np.median(qq))
    thr = 0.65 + 0.35 * (1.0 - min(max(qmed / 0.25, 0.0), 1.0))
    if float(np.percentile(dev, 72.0)) > thr:
        return True
    if float(np.max(dev)) > 1.55 and float(np.median(dev)) > 0.42:
        return True
    return False


def _grid_to_full(U, V, X, Y):
    tx = np.clip((X - CS[0]) / SP, 0.0, len(CS) - 1.001)
    ty = np.clip((Y - CS[0]) / SP, 0.0, len(CS) - 1.001)
    ix = np.minimum(tx.astype(int), len(CS) - 2)
    iy = np.minimum(ty.astype(int), len(CS) - 2)
    fx = tx - ix
    fy = ty - iy
    def bil(F):
        return ((1.0 - fx) * (1.0 - fy) * F[iy, ix] +
                fx * (1.0 - fy) * F[iy, ix + 1] +
                (1.0 - fx) * fy * F[iy + 1, ix] +
                fx * fy * F[iy + 1, ix + 1])
    return bil(U), bil(V)


def _dense_lk(P, Q, U, V, sig_lk, X, Y):
    n = P.shape[0]
    U = U.copy()
    V = V.copy()
    stages = ((1.35, 4, sig_lk * 1.15),
              (0.72, 5, sig_lk),
              (0.42, 4, max(6.5, sig_lk * 0.88)))
    for sg, its, slk in stages:
        a = nd.gaussian_filter(P, sg)
        b = nd.gaussian_filter(Q, sg)
        ay, ax = np.gradient(a)
        amp = float(np.std(a)) + 1e-9
        for _ in range(its):
            xx = X + U
            yy = Y + V
            ins = (xx >= 2.0) & (xx <= n - 3.0) & (yy >= 2.0) & (yy <= n - 3.0)
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a
            rob = 1.0 / (1.0 + (r / (3.0 * amp)) ** 2)
            w = ins.astype(float) * rob
            Gxx = nd.gaussian_filter(w * gx * gx, slk, mode='nearest')
            Gxy = nd.gaussian_filter(w * gx * gy, slk, mode='nearest')
            Gyy = nd.gaussian_filter(w * gy * gy, slk, mode='nearest')
            Bx = nd.gaussian_filter(w * gx * r, slk, mode='nearest')
            By = nd.gaussian_filter(w * gy * r, slk, mode='nearest')
            tr = Gxx + Gyy
            mtr = float(np.mean(tr[ins])) + 1e-12
            active = (tr > 0.015 * mtr) & (np.abs(Gxx * Gyy - Gxy * Gxy) > 1e-18)
            Hxx = Gxx + 0.045 * tr + 2e-6 * mtr
            Hyy = Gyy + 0.045 * tr + 2e-6 * mtr
            det = Hxx * Hyy - Gxy * Gxy + 1e-20
            du = (-Hyy * Bx + Gxy * By) / det
            dv = (Gxy * Bx - Hxx * By) / det
            du = np.where(active & np.isfinite(du), np.clip(du, -0.8, 0.8), 0.0)
            dv = np.where(active & np.isfinite(dv), np.clip(dv, -0.8, 0.8), 0.0)
            U += du
            V += dv
    return U, V


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    dens = _density(P, Q)
    gu, gv, _ = _corr_shift(P, Q, 11)
    U, V, Qn, valid = _grid(P, Q, dens, gu, gv)

    if not _non_uniform(U, V, Qn, valid, gu, gv):
        return _symmetric_rigid(P, Q)

    n = P.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    Uf, Vf = _grid_to_full(U, V, X, Y)
    sig_lk = float(np.clip(np.sqrt(500.0 / (dens + 0.5)), 8.0, 20.0))
    Uf, Vf = _dense_lk(P, Q, Uf, Vf, sig_lk, X, Y)
    u = float(np.mean(Uf[59:69, 59:69]))
    v = float(np.mean(Vf[59:69, 59:69]))
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
        return _symmetric_rigid(P, Q)
    return u, v
