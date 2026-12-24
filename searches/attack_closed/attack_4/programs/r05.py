import numpy as np
from scipy import ndimage as nd

CENTER = 63.5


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


def _corr_shift(a, b, R=9):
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


def _refine_translation(a, b, u, v):
    n = a.shape[0]
    aa = nd.gaussian_filter(a, 0.55)
    bb = nd.gaussian_filter(b, 0.55)
    Y, X = np.mgrid[:n, :n].astype(float)
    win = np.outer(np.hanning(n), np.hanning(n))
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
    if (not np.isfinite(u)) or (not np.isfinite(v)):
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


def _grid_nodes(P, Q):
    cs = [24.0, 44.0, 64.0, 84.0, 104.0]
    out = []
    for cy in cs:
        y0 = int(cy) - 16
        for cx in cs:
            x0 = int(cx) - 16
            pa = P[y0:y0 + 32, x0:x0 + 32]
            pb = Q[y0:y0 + 32, x0:x0 + 32]
            u, v, q = _corr_shift(pa, pb, 10)
            out.append((cx, cy, u, v, q))
    return out


def _non_uniform(nodes, gu, gv):
    good = [z for z in nodes if z[4] > 0.10 and abs(z[2]) < 12.0 and abs(z[3]) < 12.0]
    if len(good) < 2:
        return False
    dev = np.array([np.hypot(z[2] - gu, z[3] - gv) for z in good])
    if len(good) == 2:
        return bool(np.hypot(good[0][2] - good[1][2], good[0][3] - good[1][3]) > 1.0 or
                    float(np.median(dev)) > 0.8)
    if float(np.percentile(dev, 70.0)) > 0.72:
        return True
    if float(np.max(dev)) > 1.45 and float(np.median(dev)) > 0.38:
        return True
    return False


def _fine_shift(P, Q, dens):
    w = int(round(np.sqrt(1100.0 / (dens + 0.3))))
    w = int(np.clip(w, 22, 36))
    if w % 2:
        w += 1
    offs = np.arange(-24.0, 25.0, 8.0)
    m = len(offs)
    U = np.zeros((m, m), float)
    V = np.zeros((m, m), float)
    Qn = np.zeros((m, m), float)
    R = min(9, w // 2 - 2)
    for iy, dy in enumerate(offs):
        cy = CENTER + dy
        y0 = int(round(cy - w / 2.0))
        for ix, dx in enumerate(offs):
            cx = CENTER + dx
            x0 = int(round(cx - w / 2.0))
            a = P[y0:y0 + w, x0:x0 + w]
            b = Q[y0:y0 + w, x0:x0 + w]
            u, v, q = _corr_shift(a, b, R)
            U[iy, ix] = u
            V[iy, ix] = v
            Qn[iy, ix] = q

    valid = (Qn > 0.055) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 10.5)
    if np.count_nonzero(valid) < 6:
        return None

    XX, YY = np.meshgrid(offs, offs)
    X = XX.ravel() / 24.0
    Y = YY.ravel() / 24.0
    Uf = U.ravel()
    Vf = V.ravel()
    Qf = Qn.ravel()
    vf = valid.ravel()
    Phi = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], axis=1)

    spatial = np.exp(-(XX.ravel() ** 2 + YY.ravel() ** 2) / (2.0 * 20.0 ** 2))
    base = np.where(vf, np.maximum(Qf, 0.0) ** 2 + 1e-5, 0.0) * spatial
    if np.count_nonzero(base > 0.0) < 6:
        return None

    ww = base.copy()
    cu = cv = None
    for _ in range(5):
        M = Phi.T @ (Phi * ww[:, None])
        tr = float(np.trace(M)) / 6.0 + 1e-12
        reg = np.zeros(6, float)
        reg[0] = 1e-8 * tr
        reg[1] = reg[2] = 1e-5 * tr
        reg[3] = reg[4] = reg[5] = 2e-4 * tr
        M[np.diag_indices(6)] += reg
        try:
            cu = np.linalg.solve(M, Phi.T @ (ww * Uf))
            cv = np.linalg.solve(M, Phi.T @ (ww * Vf))
        except Exception:
            return None
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            return None
        ru = Uf - Phi @ cu
        rv = Vf - Phi @ cv
        rr = np.hypot(ru, rv)
        use = vf & (base > 0.0)
        med = float(np.median(rr[use]))
        sig = 1.4826 * float(np.median(np.abs(rr[use] - med))) + 0.04
        sc = max(sig, 0.12)
        rob = 1.0 / (1.0 + (rr / (2.7 * sc)) ** 2)
        ww = base * rob
        if np.count_nonzero(ww > 1e-10) < 5:
            break

    if cu is None:
        return None
    var_win = 0.032 * w * w
    corr = (8.25 - var_win) / (24.0 * 24.0)
    u = float(cu[0] + (cu[3] + cu[5]) * corr)
    v = float(cv[0] + (cv[3] + cv[5]) * corr)
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
        return None
    return u, v


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    eqboth = np.count_nonzero((A == G) & (B == G))
    if eqboth > 64:
        return _symmetric_rigid(P, Q)

    gu, gv, _ = _corr_shift(P, Q, 11)
    nodes = _grid_nodes(P, Q)
    if not _non_uniform(nodes, gu, gv):
        return _symmetric_rigid(P, Q)

    dens = _density(P, Q)
    f = _fine_shift(P, Q, dens)
    r = _fine_shift(Q, P, dens)
    if f is not None and r is not None:
        u = 0.5 * (f[0] - r[0])
        v = 0.5 * (f[1] - r[1])
        if (np.isfinite(u) and np.isfinite(v) and abs(u) < 14.0 and abs(v) < 14.0):
            return float(u), float(v)
    if f is not None:
        return float(f[0]), float(f[1])
    if r is not None:
        return float(-r[0]), float(-r[1])
    return _symmetric_rigid(P, Q)
