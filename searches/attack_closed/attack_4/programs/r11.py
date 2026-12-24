import numpy as np
from scipy import ndimage as nd

CEN = 63.5
VAR10 = 8.25 / (32.0 * 32.0)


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


def _corr_shift(pa, pb, R=10):
    n = pa.shape[0]
    if n < 8:
        return 0.0, 0.0, 0.0
    win = np.outer(np.hanning(n), np.hanning(n))
    a = (pa - float(np.mean(pa))) * win
    b = (pb - float(np.mean(pb))) * win
    ea = float(np.sum(a * a))
    eb = float(np.sum(b * b))
    if ea < 1e-16 or eb < 1e-16:
        return 0.0, 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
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


def _refine_translation(P, Q, u, v):
    n = P.shape[0]
    a = nd.gaussian_filter(P, 0.55, mode='nearest')
    b = nd.gaussian_filter(Q, 0.55, mode='nearest')
    Y, X = np.mgrid[:n, :n].astype(float)
    win = np.outer(np.hanning(n), np.hanning(n))
    ay, ax = np.gradient(a)
    for _ in range(4):
        xx = X + u
        yy = Y + v
        ins = (xx >= 1.0) & (xx <= n - 2.0) & (yy >= 1.0) & (yy <= n - 2.0)
        bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - a
        ww = win * ins
        g2 = gx * gx + gy * gy
        den = float(np.sum(ww * g2))
        if den < 1e-12:
            break
        sc = np.sqrt(float(np.sum(ww * g2 * r * r)) / den) + 1e-6
        rob = 1.0 / (1.0 + (r / (2.5 * sc)) ** 2)
        ww = ww * rob
        H00 = float(np.sum(ww * gx * gx))
        H01 = float(np.sum(ww * gx * gy))
        H11 = float(np.sum(ww * gy * gy))
        b0 = float(np.sum(ww * gx * r))
        b1 = float(np.sum(ww * gy * r))
        tr = H00 + H11
        H00 += 1e-9 * tr + 1e-12
        H11 += 1e-9 * tr + 1e-12
        det = H00 * H11 - H01 * H01
        if abs(det) < 1e-18:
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


def _symmetric_rigid(P, Q, g0=None):
    if g0 is None:
        u0, v0, _ = _corr_shift(P, Q, 10)
    else:
        u0, v0 = g0
    uf, vf = _refine_translation(P, Q, u0, v0)
    ur0, vr0, _ = _corr_shift(Q, P, 10)
    ur, vr = _refine_translation(Q, P, ur0, vr0)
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
            if z[4] > qmin and abs(z[2]) < 12.0 and abs(z[3]) < 12.0]


def _non_uniform(nodes, gu, gv):
    good = _good_nodes(nodes, 0.14)
    if len(good) < 2:
        return False
    devs = np.array([np.hypot(z[2] - gu, z[3] - gv) for z in good])
    if len(good) >= 3:
        if np.percentile(devs, 70.0) > 0.70:
            return True
        if np.max(devs) > 1.35 and np.percentile(devs, 50.0) > 0.35:
            return True
    else:
        if np.hypot(good[0][2] - good[1][2], good[0][3] - good[1][3]) > 1.2:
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


def _sharp_metric(nodes, p0):
    good = _good_nodes(nodes, 0.12)
    if len(good) < 4:
        return 0.0
    xs = np.array([(z[0] - CEN) / 32.0 for z in good])
    ys = np.array([(z[1] - CEN) / 32.0 for z in good])
    uu = np.array([z[2] for z in good])
    vv = np.array([z[3] for z in good])
    pu = (p0[0] + p0[1] * xs + p0[2] * ys + p0[3] * xs * xs +
          p0[4] * xs * ys + p0[5] * ys * ys)
    pv = (p0[6] + p0[7] * xs + p0[8] * ys + p0[9] * xs * xs +
          p0[10] * xs * ys + p0[11] * ys * ys)
    res = np.hypot(uu - pu, vv - pv)
    p75 = float(np.percentile(res, 75.0))
    med = float(np.median(res))
    span = float(max(np.ptp(uu), np.ptp(vv)))
    if p75 > 0.85 and span > 2.4:
        return 1.0
    if med > 0.50 and span > 1.9:
        return 0.8
    return 0.0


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
    return float(np.clip(s, 11.0, 24.0)), dens


def _lk_quadratic(P, Q, p, sigma_s):
    n = P.shape[0]
    S = 32.0
    half = min(63, int(3.5 * sigma_s) + 8)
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

    for sg, its, order in ((1.5, 5, 1), (0.8, 6, 3), (0.4, 8, 3)):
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
            tr = np.trace(H) / 12.0 + 1e-12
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


def _eval_poly_field(p, X, Y):
    x = (X - CEN) / 32.0
    y = (Y - CEN) / 32.0
    U = (p[0] + p[1] * x + p[2] * y + p[3] * x * x +
         p[4] * x * y + p[5] * y * y)
    V = (p[6] + p[7] * x + p[8] * y + p[9] * x * x +
         p[10] * x * y + p[11] * y * y)
    return U, V


def _hann_var(W):
    pos = np.arange(W, dtype=float) - 0.5 * (W - 1)
    w = np.hanning(W)
    return float(np.sum(w * pos * pos) / (np.sum(w) + 1e-12))


def _central_residual_correction(P, Q, p, dens):
    n = P.shape[0]
    Yf, Xf = np.mgrid[:n, :n].astype(float)
    Up, Vp = _eval_poly_field(p, Xf, Yf)
    Qw = nd.map_coordinates(Q, [Yf + Vp, Xf + Up], order=3, mode='nearest')

    base = int(round(np.sqrt(1800.0 / (dens + 0.4))))
    base = int(np.clip(base, 16, 32))
    if base % 2:
        base += 1
    ws = []
    for f in (1.0, 1.45, 2.1):
        w = int(round(base * f))
        if w % 2:
            w += 1
        w = int(np.clip(w, 12, 64))
        if w not in ws:
            ws.append(w)

    vxs = []
    us = []
    vs = []
    qs = []
    for W in ws:
        h = W // 2
        y0 = 64 - h
        x0 = 64 - h
        if y0 < 0 or x0 < 0 or y0 + W > n or x0 + W > n:
            continue
        a = P[y0:y0 + W, x0:x0 + W]
        b = Qw[y0:y0 + W, x0:x0 + W]
        R = int(min(6, max(2, W // 2 - 2)))
        du, dv, q = _corr_shift(a, b, R)
        if np.isfinite(du) and np.isfinite(dv) and q > 0.025:
            vxs.append(_hann_var(W))
            us.append(du)
            vs.append(dv)
            qs.append(q)

    if not vxs:
        return 0.0, 0.0

    vx = np.asarray(vxs, float)
    uu = np.asarray(us, float)
    vv = np.asarray(vs, float)
    ww = np.maximum(np.asarray(qs, float), 0.02) ** 2

    if len(vx) == 1:
        ru, rv = float(uu[0]), float(vv[0])
    else:
        Phi = np.stack([np.ones_like(vx), vx], axis=1)
        M = Phi.T @ (Phi * ww[:, None])
        tr = float(np.trace(M)) / 2.0 + 1e-12
        M[np.diag_indices(2)] += 1e-8 * tr
        try:
            cu = np.linalg.solve(M, Phi.T @ (ww * uu))
            cv = np.linalg.solve(M, Phi.T @ (ww * vv))
            target = 0.0327 * 9.0 * 9.0  # about the 10x10 central variance
            ru = float(cu[0] + cu[1] * target)
            rv = float(cv[0] + cv[1] * target)
        except Exception:
            j = int(np.argmin(np.abs(vx - 8.0)))
            ru, rv = float(uu[j]), float(vv[j])

    if not (np.isfinite(ru) and np.isfinite(rv)):
        return 0.0, 0.0
    return float(np.clip(ru, -4.5, 4.5)), float(np.clip(rv, -4.5, 4.5))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    masked = np.count_nonzero((A == G) & (B == G)) > 8
    if masked:
        return _symmetric_rigid(P, Q)

    gu, gv, _ = _corr_shift(P, Q, 10)
    nodes = _grid_nodes(P, Q)

    if not _non_uniform(nodes, gu, gv):
        return _symmetric_rigid(P, Q, (gu, gv))

    p0 = _fit_nodes(nodes, gu, gv)
    sig, dens = _estimate_sigma(P)
    sharp = _sharp_metric(nodes, p0)

    if sharp > 0.0:
        ru, rv = _central_residual_correction(P, Q, p0, dens)
        u = float(p0[0] + (p0[3] + p0[5]) * VAR10) + ru
        v = float(p0[6] + (p0[9] + p0[11]) * VAR10) + rv
        if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
            u = float(p0[0] + (p0[3] + p0[5]) * VAR10)
            v = float(p0[6] + (p0[9] + p0[11]) * VAR10)
        return float(u), float(v)

    p = _lk_quadratic(P, Q, p0.copy(), sig)
    u = float(p[0] + (p[3] + p[5]) * VAR10)
    v = float(p[6] + (p[9] + p[11]) * VAR10)
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
        u, v = float(p0[0]), float(p0[6])
    return float(u), float(v)
