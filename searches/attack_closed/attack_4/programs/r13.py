import numpy as np
from scipy import ndimage as nd

CEN = 63.5
VAR10 = 8.25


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


def _corr_shift(a, b, R=10, va=None, vb=None):
    n = a.shape[0]
    if n < 8:
        return 0.0, 0.0, 0.0
    win = np.outer(np.hanning(n), np.hanning(n))
    if va is None:
        fa = np.ones_like(a)
    else:
        fa = va.astype(float)
    if vb is None:
        fb = np.ones_like(b)
    else:
        fb = vb.astype(float)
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


def _masked_smooth(R, v, sig):
    if v is None:
        return nd.gaussian_filter(R, sig, mode='nearest')
    f = v.astype(float)
    den = nd.gaussian_filter(f, sig, mode='nearest')
    num = nd.gaussian_filter(R * f, sig, mode='nearest')
    return num / np.maximum(den, 1e-4)


def _refine_translation(a, b, u, v, va=None, vb=None):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    win = np.outer(np.hanning(n), np.hanning(n))
    aa = _masked_smooth(a, va, 0.55)
    bb = _masked_smooth(b, vb, 0.55)
    ay, ax = np.gradient(aa)
    by, bx = np.gradient(bb)
    fa = np.ones((n, n), float) if va is None else va.astype(float)
    fb = np.ones((n, n), float) if vb is None else vb.astype(float)

    for _ in range(5):
        xx = X + u
        yy = Y + v
        ins = (xx >= 1.8) & (xx <= n - 2.8) & (yy >= 1.8) & (yy <= n - 2.8)
        bw = nd.map_coordinates(bb, [yy, xx], order=3, mode='nearest')
        bxw = nd.map_coordinates(bx, [yy, xx], order=1, mode='nearest')
        byw = nd.map_coordinates(by, [yy, xx], order=1, mode='nearest')
        vbw = nd.map_coordinates(fb, [yy, xx], order=1, mode='nearest')
        gx = 0.5 * (ax + bxw)
        gy = 0.5 * (ay + byw)
        r = bw - aa
        base = win * ins * fa * np.clip(vbw, 0.0, 1.0)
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


def _symmetric_rigid(P, Q, va=None, vb=None, R=11, init=None):
    if init is None:
        u0, v0, _ = _corr_shift(P, Q, R, va, vb)
    else:
        u0, v0 = init
    ur0, vr0, _ = _corr_shift(Q, P, R, vb, va)
    uf, vf = _refine_translation(P, Q, u0, v0, va, vb)
    ur, vr = _refine_translation(Q, P, ur0, vr0, vb, va)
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
                                  Q[y0:y0 + 32, x0:x0 + 32], 10)
            out.append((cx, cy, u, v, q))
    return out


def _good_nodes(nodes, qmin=0.12):
    return [z for z in nodes
            if z[4] > qmin and abs(z[2]) < 12.5 and abs(z[3]) < 12.5]


def _non_uniform(nodes, gu, gv):
    good = [z for z in nodes if z[4] > 0.15 and abs(z[2]) < 12.5 and abs(z[3]) < 12.5]
    if len(good) < 2:
        return False
    devs = np.array([np.hypot(z[2] - gu, z[3] - gv) for z in good])
    if len(good) >= 3:
        med = float(np.median(devs))
        p70 = float(np.percentile(devs, 70.0))
        p90 = float(np.percentile(devs, 90.0))
        mx = float(np.max(devs))
        if p70 > 0.75 and med > 0.22:
            return True
        if p90 > 1.40 and med > 0.30:
            return True
        if mx > 1.85 and med > 0.42:
            return True
        uu = np.array([z[2] for z in good])
        vv = np.array([z[3] for z in good])
        su = float(np.percentile(uu, 80.0) - np.percentile(uu, 20.0))
        sv = float(np.percentile(vv, 80.0) - np.percentile(vv, 20.0))
        if np.hypot(su, sv) > 1.65 and med > 0.26:
            return True
    else:
        if np.hypot(good[0][2] - good[1][2], good[0][3] - good[1][3]) > 1.45:
            return True
    return False


def _fit_nodes(nodes, gu, gv):
    good = _good_nodes(nodes, 0.12)
    p = np.zeros(12, float)
    p[0] = gu
    p[6] = gv
    if len(good) < 3:
        return p
    xs = np.array([(z[0] - CEN) / 32.0 for z in good])
    ys = np.array([(z[1] - CEN) / 32.0 for z in good])
    us = np.array([z[2] for z in good])
    vs = np.array([z[3] for z in good])
    base_w = np.array([max(z[4], 0.02) ** 2 for z in good])
    if len(good) >= 6:
        Phi = np.stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys], axis=1)
        m = 6
    else:
        Phi = np.stack([np.ones_like(xs), xs, ys], axis=1)
        m = 3
    ww = base_w.copy()
    cu = np.zeros(m, float)
    cv = np.zeros(m, float)
    for _ in range(2):
        M = Phi.T @ (Phi * ww[:, None])
        tr = float(np.trace(M)) / m + 1e-12
        M[np.diag_indices(m)] += 1e-6 * tr
        if m == 6:
            M[3, 3] += 1e-4 * tr
            M[4, 4] += 1e-4 * tr
            M[5, 5] += 1e-4 * tr
        try:
            cu = np.linalg.solve(M, Phi.T @ (ww * us))
            cv = np.linalg.solve(M, Phi.T @ (ww * vs))
        except Exception:
            return p
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            return p
        res = np.hypot(us - Phi @ cu, vs - Phi @ cv)
        sig = 1.4826 * float(np.median(np.abs(res - float(np.median(res))))) + 0.08
        ww = base_w / (1.0 + (res / (3.0 * max(sig, 0.15))) ** 2)
    if m == 6:
        p[:6] = cu
        p[6:12] = cv
    else:
        p[:3] = cu
        p[6:9] = cv
    return p


def _estimate_sigma(P):
    S = nd.gaussian_filter(P, 0.7, mode='nearest')
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-6
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    M = (S == mx) & (S > med + 3.4 * sig)
    M[:4, :] = False
    M[-4:, :] = False
    M[:, :4] = False
    M[:, -4:] = False
    dens = float(np.count_nonzero(M)) / 163.84
    dens = float(np.clip(dens, 0.5, 16.0))
    s = np.sqrt(1500.0 / (np.pi * dens))
    return float(np.clip(s, 9.0, 24.0))


def _lk_quadratic(P, Q, p, sigma_s):
    n = P.shape[0]
    S = 32.0
    half = min(63, int(3.25 * sigma_s) + 8)
    y0 = max(0, 63 - half)
    y1 = min(n, 64 + half + 1)
    x0 = max(0, 63 - half)
    x1 = min(n, 64 + half + 1)
    Y, X = np.mgrid[y0:y1, x0:x1].astype(float)
    x = (X - CEN) / S
    y = (Y - CEN) / S
    r2 = (X - CEN) ** 2 + (Y - CEN) ** 2
    w0 = np.exp(-r2 / (2.0 * sigma_s * sigma_s))
    Phi = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1).reshape(-1, 6)

    for sg, its, order in ((1.5, 5, 1), (0.8, 6, 3), (0.42, 7, 3)):
        a = nd.gaussian_filter(P, sg, mode='nearest')
        b = nd.gaussian_filter(Q, sg, mode='nearest')
        ac = a[y0:y1, x0:x1]
        ay, ax = np.gradient(a)
        ayc = ay[y0:y1, x0:x1]
        axc = ax[y0:y1, x0:x1]
        for _ in range(its):
            U = (p[0] + p[1] * x + p[2] * y + p[3] * x * x +
                 p[4] * x * y + p[5] * y * y)
            V = (p[6] + p[7] * x + p[8] * y + p[9] * x * x +
                 p[10] * x * y + p[11] * y * y)
            yy = Y + V
            xx = X + U
            ins = (yy >= 1.0) & (yy <= n - 2.0) & (xx >= 1.0) & (xx <= n - 2.0)
            bw = nd.map_coordinates(b, [yy, xx], order=order, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5 * (axc + bx)
            gy = 0.5 * (ayc + by)
            r = bw - ac
            ww = w0 * ins
            g2 = gx * gx + gy * gy
            den = float(np.sum(ww * g2))
            if den < 1e-12:
                break
            sc = np.sqrt(float(np.sum(ww * g2 * r * r)) / den) + 1e-6
            rob = 1.0 / (1.0 + (r / (2.2 * sc)) ** 2)
            w = ww * rob
            gxf = gx.ravel()
            gyf = gy.ravel()
            wf = w.ravel()
            rf = r.ravel()
            J = np.empty((gxf.size, 12), float)
            J[:, :6] = Phi * gxf[:, None]
            J[:, 6:] = Phi * gyf[:, None]
            H = J.T @ (J * wf[:, None])
            rhs = J.T @ (wf * rf)
            tr = float(np.trace(H)) / 12.0 + 1e-12
            reg = np.zeros(12, float)
            reg[[0, 6]] = 1e-9 * tr
            reg[[1, 2, 7, 8]] = 2e-5 * tr
            reg[[3, 4, 5, 9, 10, 11]] = 5e-4 * tr
            H[np.diag_indices(12)] += reg
            try:
                dp = -np.linalg.solve(H, rhs)
            except Exception:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[6] = np.clip(dp[6], -1.0, 1.0)
            ii = [1, 2, 7, 8]
            dp[ii] = np.clip(dp[ii], -1.5, 1.5)
            jj = [3, 4, 5, 9, 10, 11]
            dp[jj] = np.clip(dp[jj], -1.0, 1.0)
            p = p + dp
            if abs(dp[0]) + abs(dp[6]) < 5e-4 and np.max(np.abs(dp[ii + jj])) < 2e-3:
                break
    return p


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    eq = int(np.count_nonzero((A == G) & (B == G)))
    if eq > 8:
        va = (A != G)
        vb = (B != G)
        if int(np.count_nonzero(va)) < 40:
            va = None
        if int(np.count_nonzero(vb)) < 40:
            vb = None
        u0, v0, _ = _corr_shift(P, Q, 10, va, vb)
        if np.hypot(u0, v0) <= 3.6:
            return _symmetric_rigid(P, Q, va, vb, 4, (u0, v0))

    gu, gv, _ = _corr_shift(P, Q, 11)
    nodes = _grid_nodes(P, Q)
    if not _non_uniform(nodes, gu, gv):
        return _symmetric_rigid(P, Q, None, None, 11, (gu, gv))

    p0 = _fit_nodes(nodes, gu, gv)
    sig = _estimate_sigma(P)
    p = _lk_quadratic(P, Q, p0.copy(), sig)

    var10 = VAR10 / (32.0 * 32.0)
    u = float(p[0] + (p[3] + p[5]) * var10)
    v = float(p[6] + (p[9] + p[11]) * var10)
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
        u = float(p0[0] + (p0[3] + p0[5]) * var10)
        v = float(p0[6] + (p0[9] + p0[11]) * var10)
        if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
            return _symmetric_rigid(P, Q, None, None, 11, (gu, gv))
    return float(u), float(v)
