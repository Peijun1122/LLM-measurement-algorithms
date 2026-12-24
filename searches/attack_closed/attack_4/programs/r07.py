import numpy as np
from scipy import ndimage as nd

CEN = 63.5
GRID_CS = np.linspace(21.0, 106.0, 7)
CP_COARSE = np.linspace(0.0, 127.0, 5)
CP_FINE = np.array([0.0, 28.0, 49.0, 57.0, 63.5, 70.0, 78.0, 99.0, 127.0])
_REGCACHE = {}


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


def _corr_shift(a, b, R=10):
    n = a.shape[0]
    if n < 8:
        return 0.0, 0.0, 0.0
    win = np.outer(np.hanning(n), np.hanning(n))
    aa = (a - float(np.mean(a))) * win
    bb = (b - float(np.mean(b))) * win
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


def _refine_translation(a, b, u, v, validA=None, validB=None):
    n = a.shape[0]
    aa = nd.gaussian_filter(a, 0.55, mode='nearest')
    bb = nd.gaussian_filter(b, 0.55, mode='nearest')
    Y, X = np.mgrid[:n, :n].astype(float)
    win = np.outer(np.hanning(n), np.hanning(n))
    ay, ax = np.gradient(aa)
    if validA is None:
        va = np.ones((n, n), float)
    else:
        va = validA.astype(float)
    if validB is None:
        vb = np.ones((n, n), float)
    else:
        vb = validB.astype(float)
    for _ in range(5):
        xx = X + u
        yy = Y + v
        ins = (xx >= 1.5) & (xx <= n - 2.5) & (yy >= 1.5) & (yy <= n - 2.5)
        bw = nd.map_coordinates(bb, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        vbw = nd.map_coordinates(vb, [yy, xx], order=1, mode='nearest')
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - aa
        ww = win * ins * va * np.clip(vbw, 0.0, 1.0)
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


def _symmetric_rigid(P, Q, validP=None, validQ=None):
    u0, v0, _ = _corr_shift(P, Q, 11)
    uf, vf = _refine_translation(P, Q, u0, v0, validP, validQ)
    ur0, vr0, _ = _corr_shift(Q, P, 11)
    ur, vr = _refine_translation(Q, P, ur0, vr0, validQ, validP)
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    if (not np.isfinite(u)) or (not np.isfinite(v)):
        return float(u0), float(v0)
    return float(u), float(v)


def _inpaint(R, m):
    if not np.any(m):
        return R
    valid = (~m).astype(float)
    num = nd.gaussian_filter(np.where(m, 0.0, R), 0.9, mode='nearest')
    den = nd.gaussian_filter(valid, 0.9, mode='nearest')
    fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)
    out = R.copy()
    out[m] = fill[m]
    return out


def _density(R):
    D = nd.gaussian_filter(R, 0.80, mode='nearest') - nd.gaussian_filter(R, 2.20, mode='nearest')
    med = float(np.median(D))
    q15 = float(np.percentile(D, 15.0))
    sig = max((med - q15) / 1.036, 1e-6)
    M = (D == nd.maximum_filter(D, size=3, mode='nearest')) & (D > med + 3.0 * sig)
    M[:4, :] = M[-4:, :] = False
    M[:, :4] = M[:, -4:] = False
    return float(np.clip(np.count_nonzero(M) / 163.84, 0.5, 14.0))


def _grid_flow(P, Q, dens):
    w = int(round(np.sqrt(1400.0 / (dens + 0.4))))
    w = int(np.clip(w, 24, 38))
    if w % 2:
        w += 1
    h = w // 2
    m = len(GRID_CS)
    U = np.zeros((m, m), float)
    V = np.zeros((m, m), float)
    Qn = np.zeros((m, m), float)
    R = 10
    for iy, cy in enumerate(GRID_CS):
        y0 = int(round(cy)) - h
        for ix, cx in enumerate(GRID_CS):
            x0 = int(round(cx)) - h
            y0c = int(np.clip(y0, 0, 128 - w))
            x0c = int(np.clip(x0, 0, 128 - w))
            a = P[y0c:y0c + w, x0c:x0c + w]
            b = Q[y0c:y0c + w, x0c:x0c + w]
            u, v, q = _corr_shift(a, b, R)
            U[iy, ix] = u
            V[iy, ix] = v
            Qn[iy, ix] = q

    valid = (Qn > 0.055) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 12.5)
    if not np.any(valid):
        return np.zeros_like(U), np.zeros_like(V), Qn
    XX, YY = np.meshgrid(GRID_CS, GRID_CS)
    xv, yv = XX[valid], YY[valid]
    uv, vv = U[valid], V[valid]
    wv = np.maximum(Qn[valid], 0.01) ** 2
    Uf, Vf = U.copy(), V.copy()
    for iy in range(m):
        for ix in range(m):
            if valid[iy, ix]:
                continue
            d2 = (xv - GRID_CS[ix]) ** 2 + (yv - GRID_CS[iy]) ** 2
            ww = wv / (d2 + 49.0)
            ss = float(np.sum(ww)) + 1e-12
            Uf[iy, ix] = float(np.sum(ww * uv) / ss)
            Vf[iy, ix] = float(np.sum(ww * vv) / ss)
    return Uf, Vf, Qn


def _non_uniform(U, V, Qn):
    valid = (Qn > 0.065) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 12.5)
    k = int(np.count_nonzero(valid))
    if k < 4:
        return False
    uu = U[valid]
    vv = V[valid]
    refu = float(np.median(uu))
    refv = float(np.median(vv))
    devs = np.hypot(U - refu, V - refv)
    gd = devs[valid]
    med = float(np.median(gd))
    p75 = float(np.percentile(gd, 75.0))
    p90 = float(np.percentile(gd, 90.0))
    if p75 > 0.68:
        return True
    if p90 > 1.15 and p75 > 0.40:
        return True
    if med > 0.35 and float(np.max(gd)) > 1.20:
        return True
    spanu = float(np.percentile(uu, 80.0) - np.percentile(uu, 20.0))
    spanv = float(np.percentile(vv, 80.0) - np.percentile(vv, 20.0))
    if np.hypot(spanu, spanv) > 1.20 and med > 0.20:
        return True
    c = 3
    if Qn[c, c] > 0.13 and devs[c, c] > 1.05:
        nb = [(c - 1, c), (c + 1, c), (c, c - 1), (c, c + 1)]
        if any(Qn[y, x] > 0.075 and devs[y, x] > 0.50 for y, x in nb):
            return True
    return False


def _reg_matrices(m):
    if m in _REGCACHE:
        return _REGCACHE[m]
    K = m * m
    Lrows = []
    for y in range(1, m - 1):
        for x in range(1, m - 1):
            row = np.zeros(K, float)
            k = y * m + x
            row[k] = 4.0
            row[k - 1] = -1.0
            row[k + 1] = -1.0
            row[k - m] = -1.0
            row[k + m] = -1.0
            Lrows.append(row)
    if Lrows:
        L = np.stack(Lrows, axis=0)
        LTL = L.T @ L
    else:
        LTL = np.zeros((K, K), float)
    Drows = []
    for y in range(m):
        for x in range(m):
            k = y * m + x
            if x + 1 < m:
                row = np.zeros(K, float)
                row[k] = 1.0
                row[k + 1] = -1.0
                Drows.append(row)
            if y + 1 < m:
                row = np.zeros(K, float)
                row[k] = 1.0
                row[k + m] = -1.0
                Drows.append(row)
    D = np.stack(Drows, axis=0)
    DTD = D.T @ D
    _REGCACHE[m] = (LTL, DTD)
    return LTL, DTD


def _make_basis(cp):
    n = 128
    pos = np.arange(n, dtype=float)
    idx = np.searchsorted(cp, pos, side='right') - 1
    idx = np.clip(idx, 0, len(cp) - 2)
    fr = (pos - cp[idx]) / (cp[idx + 1] - cp[idx])
    fr = np.clip(fr, 0.0, 1.0)
    m = len(cp)
    iy0 = idx[:, None] * np.ones((1, n), dtype=int)
    ix0 = idx[None, :] * np.ones((n, 1), dtype=int)
    fy = fr[:, None] * np.ones((1, n), float)
    fx = fr[None, :] * np.ones((n, 1), float)
    k00 = iy0 * m + ix0
    k01 = iy0 * m + (ix0 + 1)
    k10 = (iy0 + 1) * m + ix0
    k11 = (iy0 + 1) * m + (ix0 + 1)
    w00 = (1.0 - fy) * (1.0 - fx)
    w01 = (1.0 - fy) * fx
    w10 = fy * (1.0 - fx)
    w11 = fy * fx
    return (k00, k01, k10, k11, w00, w01, w10, w11)


def _eval_ctrl(Uc, Vc, basis):
    k00, k01, k10, k11, w00, w01, w10, w11 = basis
    uf = Uc.ravel()
    vf = Vc.ravel()
    U = w00 * uf[k00] + w01 * uf[k01] + w10 * uf[k10] + w11 * uf[k11]
    V = w00 * vf[k00] + w01 * vf[k01] + w10 * vf[k10] + w11 * vf[k11]
    return U, V


def _sample_ctrl(U, cp, qx, qy):
    qx = np.asarray(qx, float)
    qy = np.asarray(qy, float)
    Xq, Yq = np.meshgrid(qx, qy)
    xf = Xq.ravel()
    yf = Yq.ravel()

    def ax(pos):
        idx = np.searchsorted(cp, pos, side='right') - 1
        idx = np.clip(idx, 0, len(cp) - 2)
        fr = (pos - cp[idx]) / (cp[idx + 1] - cp[idx])
        fr = np.clip(fr, 0.0, 1.0)
        return idx, fr

    ix, fx = ax(xf)
    iy, fy = ax(yf)
    z = ((1.0 - fy) * ((1.0 - fx) * U[iy, ix] + fx * U[iy, ix + 1]) +
         fy * ((1.0 - fx) * U[iy + 1, ix] + fx * U[iy + 1, ix + 1]))
    return z.reshape(len(qy), len(qx))


def _optimize(P, Q, Uc, Vc, cp, basis, sigma, niter, alpha1, alpha2, target=2600):
    n = 128
    m = len(cp)
    K = m * m
    Y, X = np.mgrid[:n, :n].astype(float)
    a = nd.gaussian_filter(P, sigma, mode='nearest')
    b = nd.gaussian_filter(Q, sigma, mode='nearest')
    ay, ax = np.gradient(a)
    by, bx = np.gradient(b)
    amp = float(np.std(a)) + 1e-9
    LTL, DTD = _reg_matrices(m)
    meanL = float(np.trace(LTL)) / K + 1e-12
    meanD = float(np.trace(DTD)) / K + 1e-12
    k00, k01, k10, k11, w00, w01, w10, w11 = basis
    kflat = [k00.ravel(), k01.ravel(), k10.ravel(), k11.ravel()]
    wflat = [w00.ravel(), w01.ravel(), w10.ravel(), w11.ravel()]

    for _ in range(niter):
        U, V = _eval_ctrl(Uc, Vc, basis)
        xx = X + U
        yy = Y + V
        ins = (xx >= 2.0) & (xx <= n - 3.0) & (yy >= 2.0) & (yy <= n - 3.0)
        Qw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        bxw = nd.map_coordinates(bx, [yy, xx], order=2, mode='nearest')
        byw = nd.map_coordinates(by, [yy, xx], order=2, mode='nearest')
        gx = 0.5 * (ax + bxw)
        gy = 0.5 * (ay + byw)
        r = Qw - a
        g2 = gx * gx + gy * gy
        valid = ins & (g2 > 1e-18)
        idx_all = np.flatnonzero(valid.ravel())
        if idx_all.size < 12:
            break
        g2f = g2.ravel()
        if idx_all.size > target:
            part = np.argpartition(g2f[idx_all], -target)[-target:]
            sel = idx_all[part]
        else:
            sel = idx_all
        N = sel.size
        gxf = gx.ravel()[sel]
        gyf = gy.ravel()[sel]
        rf = r.ravel()[sel]
        medabs = float(np.median(np.abs(rf)))
        sc = max(1.4826 * medabs, 0.03 * amp, 1e-6)
        ww = 1.0 / (1.0 + (rf / (2.5 * sc)) ** 2)
        ww = np.maximum(ww, 1e-5)

        rows = np.arange(N)
        J = np.zeros((N, 2 * K), float)
        for karr, warr in zip(kflat, wflat):
            col = karr[sel]
            wwv = warr[sel]
            J[rows, col] += gxf * wwv
            J[rows, K + col] += gyf * wwv
        sw = np.sqrt(ww)
        Jw = J * sw[:, None]
        H = Jw.T @ Jw
        rhs_data = Jw.T @ (rf * sw)

        sd = float(np.trace(H)) / (2.0 * K) + 1e-12
        lam2 = alpha2 * sd / meanL
        lam1 = alpha1 * sd / meanD
        R = lam2 * LTL + lam1 * DTD
        H[:K, :K] += R
        H[K:, K:] += R
        mu = 1e-6 * sd
        H[np.diag_indices(2 * K)] += mu
        rhs = -rhs_data.copy()
        rhs[:K] -= R @ Uc.ravel()
        rhs[K:] -= R @ Vc.ravel()
        try:
            delta = np.linalg.solve(H, rhs)
        except Exception:
            break
        if not np.all(np.isfinite(delta)):
            break
        delta = np.clip(delta, -1.5, 1.5)
        Uc = Uc + delta[:K].reshape(m, m)
        Vc = Vc + delta[K:].reshape(m, m)
        if float(np.max(np.abs(delta))) < 1.5e-3:
            break
    return Uc, Vc


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    masked = np.count_nonzero((A == G) & (B == G)) > 12
    if masked:
        mP = (A == G)
        mQ = (B == G)
        Pf = _inpaint(P, mP)
        Qf = _inpaint(Q, mQ)
        return _symmetric_rigid(Pf, Qf, ~mP, ~mQ)

    dens = 0.5 * (_density(P) + _density(Q))
    U, V, Qn = _grid_flow(P, Q, dens)
    gu, gv, _ = _corr_shift(P, Q, 11)

    if not _non_uniform(U, V, Qn):
        return _symmetric_rigid(P, Q)

    Uinit = _sample_ctrl(U, GRID_CS, CP_COARSE, CP_COARSE)
    Vinit = _sample_ctrl(V, GRID_CS, CP_COARSE, CP_COARSE)
    bcoarse = _make_basis(CP_COARSE)
    Uc, Vc = _optimize(P, Q, Uinit, Vinit, CP_COARSE, bcoarse,
                       1.7, 5, 0.020, 0.55, target=1800)

    Uf = _sample_ctrl(Uc, CP_COARSE, CP_FINE, CP_FINE)
    Vf = _sample_ctrl(Vc, CP_COARSE, CP_FINE, CP_FINE)
    bfine = _make_basis(CP_FINE)
    Uf, Vf = _optimize(P, Q, Uf, Vf, CP_FINE, bfine,
                       0.9, 5, 0.006, 0.18, target=2600)
    Uf, Vf = _optimize(P, Q, Uf, Vf, CP_FINE, bfine,
                       0.42, 4, 0.0015, 0.035, target=3200)

    Ufull, Vfull = _eval_ctrl(Uf, Vf, bfine)
    u = float(np.mean(Ufull[59:69, 59:69]))
    v = float(np.mean(Vfull[59:69, 59:69]))
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
        Ui = _sample_ctrl(U, GRID_CS, np.array([CEN]), np.array([CEN]))[0, 0]
        Vi = _sample_ctrl(V, GRID_CS, np.array([CEN]), np.array([CEN]))[0, 0]
        if np.isfinite(Ui) and np.isfinite(Vi) and abs(Ui) < 14.0 and abs(Vi) < 14.0:
            return float(Ui), float(Vi)
        return _symmetric_rigid(P, Q)
    return u, v
