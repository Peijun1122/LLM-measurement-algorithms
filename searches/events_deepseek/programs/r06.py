import numpy as np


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


def _time_basis(t, Tm):
    tau = t / Tm
    q = np.where(np.abs(tau) < 1.0, 1.0 - tau * tau, 0.0)
    w = q * q
    dw = -4.0 * tau * q
    a0 = w
    d0 = dw / Tm
    a1 = tau * w
    d1 = (w + tau * dw) / Tm
    return ((a0, d0), (a1, d1))


def _solve(x, y, t, pol, u, v, R, J, Tm):
    X = x - u * t
    Y = y - v * t
    m = (np.abs(X) < R) & (np.abs(Y) < R)
    cnt = int(np.sum(m))
    if cnt < 18:
        return None, cnt

    Xs = X[m]
    Ys = Y[m]
    ts = t[m]
    ps = pol[m]

    Fx, Dx = _basis(Xs / R, J)
    Fy, Dy = _basis(Ys / R, J)
    Dx = Dx / R
    Dy = Dy / R
    Fx2 = Fx * Fx
    Fy2 = Fy * Fy
    Dx2 = Dx * Dx
    Dy2 = Dy * Dy

    tfuncs = _time_basis(ts, Tm)
    pos = (ps > 0.0).astype(np.float64)
    neg = 1.0 - pos

    AXs, AYs, BBs, V0s, V1s = [], [], [], [], []
    for mf in (pos, neg):
        if float(mf.sum()) < 3.0:
            continue
        for a, da in tfuncs:
            cp = a * mf
            cd = da * mf

            AX = (Dx * cp) @ Fy.T
            AY = (Fx * cp) @ Dy.T
            BT = (Fx * cd) @ Fy.T

            V0 = (Fx2 * (cd * cd)) @ Fy2.T
            V1 = ((Dx2 * (cp * cp)) @ Fy2.T
                  + (Fx2 * (cp * cp)) @ Dy2.T)

            AXs.append(AX.ravel())
            AYs.append(AY.ravel())
            BBs.append((-BT).ravel())
            V0s.append(V0.ravel())
            V1s.append(V1.ravel())

    if not AXs:
        return None, cnt

    AX = np.concatenate(AXs)
    AY = np.concatenate(AYs)
    BB = np.concatenate(BBs)
    V0 = np.maximum(np.concatenate(V0s), 0.0)
    V1 = np.maximum(np.concatenate(V1s), 0.0)

    s2 = 180.0 ** 2
    sol = np.zeros(2, dtype=np.float64)
    ok_any = False

    for _ in range(2):
        var = V0 + s2 * V1 + 1e-24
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
        eps = 1e-7 * tr + 1e-24
        M00 += eps
        M11 += eps
        det = M00 * M11 - M01 * M01
        if det <= 1e-30:
            break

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
        ok_any = True
        s2 = min(max(su * su + sv * sv + 60.0 ** 2, 60.0 ** 2), 1.0e6)

    if not ok_any:
        return None, cnt
    return sol, cnt


def _fallback(x, y, t):
    if t.size < 4:
        return 0.0, 0.0
    tc = t - t.mean()
    den = float(tc @ tc) + 1e-18
    u = float((tc @ x) / den)
    v = float((tc @ y) / den)
    if not np.isfinite(u):
        u = 0.0
    if not np.isfinite(v):
        v = 0.0
    return float(np.clip(u, -800.0, 800.0)), float(np.clip(v, -800.0, 800.0))


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    m = (np.isfinite(x) & np.isfinite(y)
         & np.isfinite(t) & np.isfinite(p))
    x = x[m]
    y = y[m]
    t = t[m]
    p = p[m]
    n = t.size

    if n < 12:
        return _fallback(x, y, t)

    Tm = float(np.abs(t).max())
    if Tm < 1e-9:
        return _fallback(x, y, t)

    u = 0.0
    v = 0.0
    J = 2 if n >= 120 else 1

    # Coarse-to-fine motion-compensated supports around the centre worldline.
    stages = [(18.0, 3, 1.0),
              (13.5, 3, 0.85),
              (10.8, 3, 0.75)]

    u_mid, v_mid = 0.0, 0.0

    for si, (R, iters, damp0) in enumerate(stages):
        for it in range(iters):
            sol, cnt = _solve(x, y, t, p, u, v, R, J, Tm)
            if sol is None:
                break

            damp = damp0 if it == 0 else 0.72
            du = damp * sol[0]
            dv = damp * sol[1]
            step = np.hypot(du, dv)
            if step > 700.0:
                du *= 700.0 / step
                dv *= 700.0 / step

            u += du
            v += dv
            if not (np.isfinite(u) and np.isfinite(v)):
                return _fallback(x, y, t)

            if np.hypot(du, dv) < 0.35:
                break

        if si == 1:
            u_mid, v_mid = u, v

        # If the local support becomes too sparse, stop shrinking.
        if si == 2:
            _, cnt = _solve(x, y, t, p, u, v, R, J, Tm)
            if cnt < 55:
                u, v = u_mid, v_mid

    # Slow patches need a larger support to keep random-half agreement.
    if np.hypot(u, v) < 38.0:
        u2, v2 = u_mid, v_mid
        for it in range(2):
            sol, cnt = _solve(x, y, t, p, u2, v2, 13.5, J, Tm)
            if sol is None:
                break
            d = 0.75 if it == 0 else 0.6
            u2 += d * sol[0]
            v2 += d * sol[1]
            if not (np.isfinite(u2) and np.isfinite(v2)):
                u2, v2 = u, v
                break
        if np.isfinite(u2) and np.isfinite(v2):
            u, v = u2, v2

    if not (np.isfinite(u) and np.isfinite(v)):
        return _fallback(x, y, t)

    return float(np.clip(u, -800.0, 800.0)), float(np.clip(v, -800.0, 800.0))
