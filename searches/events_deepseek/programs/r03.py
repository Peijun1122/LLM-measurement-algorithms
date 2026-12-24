import numpy as np


def _win(x, a, b):
    ax = np.abs(x)
    W = np.zeros_like(x)
    dW = np.zeros_like(x)
    m0 = ax <= a
    W[m0] = 1.0
    m1 = (ax > a) & (ax < b)
    if np.any(m1):
        q = (ax[m1] - a) / (b - a)
        W[m1] = 0.5 * (1.0 + np.cos(np.pi * q))
        dW[m1] = -0.5 * np.pi * np.sin(np.pi * q) / (b - a) * np.sign(x[m1])
    return W, dW


def _basis(s, J):
    inside = np.abs(s) < 1.0
    e = np.where(inside, 0.5 * (1.0 + np.cos(np.pi * s)), 0.0)
    de = np.where(inside, -0.5 * np.pi * np.sin(np.pi * s), 0.0)
    F = [e]
    D = [de]
    for j in range(1, J + 1):
        w = j * np.pi
        c = np.cos(w * s)
        sn = np.sin(w * s)
        F.append(e * c)
        D.append(de * c - e * w * sn)
        F.append(e * sn)
        D.append(de * sn + e * w * c)
    return np.asarray(F), np.asarray(D)


def _time_basis(t):
    Tm = 0.025
    tau = t / Tm
    inside = np.abs(tau) < 1.0
    q = np.where(inside, 1.0 - tau * tau, 0.0)
    w = q * q
    dw = -4.0 * tau * q
    ps0 = w
    dp0 = dw / Tm
    ps1 = tau * w
    dp1 = (w + tau * dw) / Tm
    return ((ps0, dp0), (ps1, dp1))


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    A_WIN = 11.0
    B_WIN = 15.0

    m = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
        & (np.abs(x) < B_WIN) & (np.abs(y) < B_WIN)
    )
    if not np.any(m):
        return 0.0, 0.0

    x = x[m]
    y = y[m]
    t = t[m]
    p = p[m]

    wx, dwx = _win(x, A_WIN, B_WIN)
    wy, dwy = _win(y, A_WIN, B_WIN)
    good = (wx * wy) > 1e-8
    if np.sum(good) < 12:
        if x.size < 4:
            return 0.0, 0.0
        tc = t - t.mean()
        den = float(tc @ tc) + 1e-18
        u = float((tc @ x) / den)
        v = float((tc @ y) / den)
        return float(np.clip(u, -800.0, 800.0)), float(np.clip(v, -800.0, 800.0))

    x = x[good]
    y = y[good]
    t = t[good]
    p = p[good]
    wx = wx[good]
    wy = wy[good]
    dwx = dwx[good]
    dwy = dwy[good]
    n = t.size

    sw = wx * wy
    total = float(sw.sum())
    u = 0.0
    v = 0.0
    if total > 1e-9:
        tbar = float(sw @ t) / total
        xbar = float(sw @ x) / total
        ybar = float(sw @ y) / total
        tc = t - tbar
        den = float(np.sum(sw * tc * tc))
        if den > 1e-12:
            u = float(np.sum(sw * tc * (x - xbar)) / den)
            v = float(np.sum(sw * tc * (y - ybar)) / den)
            if not np.isfinite(u):
                u = 0.0
            if not np.isfinite(v):
                v = 0.0
            u = float(np.clip(u, -800.0, 800.0))
            v = float(np.clip(v, -800.0, 800.0))

    if n < 120:
        rfin = 13.5
    elif n < 400:
        rfin = 12.5
    elif n < 1200:
        rfin = 11.0
    else:
        rfin = 9.5

    if n < 35:
        Jc = 0
    elif n < 90:
        Jc = 1
    else:
        Jc = 2

    if n < 90:
        Jf = 1
    elif n < 600:
        Jf = 2
    else:
        Jf = 3

    Jmid = max(Jc, min(2, Jf))
    radii = (16.0, max(12.5, rfin + 1.5), rfin)
    orders = (Jc, Jmid, Jf)

    tfuncs = _time_basis(t)
    pos = (p > 0.0).astype(np.float64)
    neg = 1.0 - pos

    for R, J in zip(radii, orders):
        X = x - u * t
        Y = y - v * t

        Fx, Dx = _basis(X / R, J)
        Fy, Dy = _basis(Y / R, J)

        hx = wx[None, :] * Fx
        hy = wy[None, :] * Fy
        pdx = wx[None, :] * (Dx / R)
        pdy = wy[None, :] * (Dy / R)

        gx = dwx[None, :] * Fx + pdx
        gy = dwy[None, :] * Fy + pdy

        hx2 = hx * hx
        hy2 = hy * hy
        gx2 = gx * gx
        gy2 = gy * gy

        AXs = []
        AYs = []
        BBs = []
        V0s = []
        V1s = []

        for mf in (pos, neg):
            if float(mf.sum()) < 0.5:
                continue
            for ps, dps in tfuncs:
                cp = ps * mf
                cd = dps * mf

                AX = (gx * cp) @ hy.T
                AY = (hx * cp) @ gy.T

                BT = (
                    -u * ((pdx * cp) @ hy.T)
                    - v * ((hx * cp) @ pdy.T)
                    + ((hx * cd) @ hy.T)
                )
                BB = -BT

                cp2 = cp * cp
                cd2 = cd * cd

                V0 = (hx2 * cd2) @ hy2.T
                V1 = ((gx2 * cp2) @ hy2.T) + ((hx2 * cp2) @ gy2.T)

                AXs.append(AX.ravel())
                AYs.append(AY.ravel())
                BBs.append(BB.ravel())
                V0s.append(V0.ravel())
                V1s.append(V1.ravel())

        if not AXs:
            continue

        AX = np.concatenate(AXs)
        AY = np.concatenate(AYs)
        BB = np.concatenate(BBs)
        V0 = np.maximum(np.concatenate(V0s), 0.0)
        V1 = np.maximum(np.concatenate(V1s), 0.0)

        s2 = min(max(u * u + v * v + 2500.0, 2500.0), 1.0e6)
        sol = np.array([u, v], dtype=np.float64)

        for _ in range(2):
            var = V0 + s2 * V1 + 1e-12
            wt = 1.0 / np.sqrt(var)
            ix = AX * wt
            iy = AY * wt
            z = BB * wt

            M00 = float(ix @ ix)
            M01 = float(ix @ iy)
            M11 = float(iy @ iy)
            r0 = float(ix @ z)
            r1 = float(iy @ z)

            tr = M00 + M11
            if tr <= 1e-20:
                break
            eps = 1e-9 * tr + 1e-18
            M00 += eps
            M11 += eps

            det = M00 * M11 - M01 * M01
            if det <= 1e-30:
                continue

            su = (r0 * M11 - r1 * M01) / det
            sv = (r1 * M00 - r0 * M01) / det
            if not (np.isfinite(su) and np.isfinite(sv)):
                break

            nrm = np.hypot(su, sv)
            if nrm > 800.0:
                su *= 800.0 / nrm
                sv *= 800.0 / nrm
            sol[0] = su
            sol[1] = sv
            s2 = min(max(su * su + sv * sv + 2500.0, 2500.0), 1.0e6)

        if np.isfinite(sol[0]) and np.isfinite(sol[1]):
            du = sol[0] - u
            dv = sol[1] - v
            step = np.hypot(du, dv)
            if step > 700.0:
                du *= 700.0 / step
                dv *= 700.0 / step
            u += du
            v += dv
            u = float(np.clip(u, -800.0, 800.0))
            v = float(np.clip(v, -800.0, 800.0))

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(u), float(v)
