import numpy as np
from scipy.optimize import minimize


def _taper_abs(a, flat, outer):
    w = np.zeros_like(a)
    w[a <= flat] = 1.0
    m = (a > flat) & (a < outer)
    if np.any(m):
        q = (a[m] - flat) / (outer - flat)
        w[m] = 0.5 * (1.0 + np.cos(np.pi * q))
    return w


def _pilot(x, y, t):
    n = t.size
    if n < 4:
        return 0.0, 0.0

    wx = _taper_abs(np.abs(x), 12.0, 20.0)
    wy = _taper_abs(np.abs(y), 12.0, 20.0)
    w = wx * wy
    keep = w > 1.0e-4
    if np.sum(keep) < 24:
        wx = _taper_abs(np.abs(x), 16.0, 29.0)
        wy = _taper_abs(np.abs(y), 16.0, 29.0)
        w = wx * wy
        keep = w > 1.0e-4
    if np.sum(keep) < 8:
        w = np.ones_like(t)
        keep = np.ones(t.size, dtype=bool)

    xs, ys, ts, ws = x[keep], y[keep], t[keep], w[keep]
    sw = float(ws.sum())
    if sw <= 1.0e-12:
        return 0.0, 0.0

    tb = float(ws @ ts) / sw
    xb = float(ws @ xs) / sw
    yb = float(ws @ ys) / sw
    tc = ts - tb
    den = float(ws @ (tc * tc))
    if den <= 1.0e-16:
        return 0.0, 0.0

    u = float((ws @ (tc * (xs - xb))) / den)
    v = float((ws @ (tc * (ys - yb))) / den)
    if not np.isfinite(u):
        u = 0.0
    if not np.isfinite(v):
        v = 0.0
    u = float(np.clip(u, -750.0, 750.0))
    v = float(np.clip(v, -750.0, 750.0))
    return u, v


def _setup(N, L, sig):
    h = 2.0 * L / N
    kx = (2.0 * np.pi * np.fft.rfftfreq(N, d=h))[None, :]
    ky = (2.0 * np.pi * np.fft.fftfreq(N, d=h))[:, None]
    G = np.exp(-0.5 * sig * sig * (kx * kx + ky * ky))
    return (N, L, h, G)


def _cm_eval(u, v, X0, Y0, t, w, sw2, st, need_grad=False):
    N, L, h, G = st
    X = X0 - u * t
    Y = Y0 - v * t

    a = (X + L) / h
    b = (Y + L) / h
    i = np.floor(a).astype(np.int64)
    j = np.floor(b).astype(np.int64)
    fa = a - i
    fb = b - j
    ok = (i >= 0) & (i < N - 1) & (j >= 0) & (j < N - 1)
    if not np.any(ok):
        if need_grad:
            return -1.0e30, 0.0, 0.0
        return -1.0e30

    ii = i[ok]
    jj = j[ok]
    aa = fa[ok]
    bb = fb[ok]
    wo = w[ok]
    to = t[ok]

    k = jj * N + ii
    I = np.bincount(k, wo * (1.0 - aa) * (1.0 - bb), minlength=N * N)
    I += np.bincount(k + 1, wo * aa * (1.0 - bb), minlength=N * N)
    I += np.bincount(k + N, wo * (1.0 - aa) * bb, minlength=N * N)
    I += np.bincount(k + N + 1, wo * aa * bb, minlength=N * N)
    I = I.reshape(N, N)

    FI = np.fft.rfft2(I)
    E = np.fft.irfft2(FI * G, s=(N, N))
    val = float(h * h * np.sum(E * E) / sw2)
    if not np.isfinite(val):
        if need_grad:
            return -1.0e30, 0.0, 0.0
        return -1.0e30

    if not need_grad:
        return val

    H = np.fft.irfft2(np.fft.rfft2(E) * G, s=(N, N))
    h00 = H[jj, ii]
    h10 = H[jj, ii + 1]
    h01 = H[jj + 1, ii]
    h11 = H[jj + 1, ii + 1]

    term_x = -(1.0 - bb) * h00 + (1.0 - bb) * h10 - bb * h01 + bb * h11
    term_y = -(1.0 - aa) * h00 - aa * h10 + (1.0 - aa) * h01 + aa * h11

    c = -2.0 * h / sw2
    gu = c * float(np.sum(wo * to * term_x))
    gv = c * float(np.sum(wo * to * term_y))
    if not (np.isfinite(gu) and np.isfinite(gv)):
        return val, 0.0, 0.0
    return val, gu, gv


def _lbfgs_cm(u0, v0, X0, Y0, t, w, sw2, st, maxit, lim):
    def fun(z):
        u = 100.0 * z[0]
        v = 100.0 * z[1]
        val, gu, gv = _cm_eval(u, v, X0, Y0, t, w, sw2, st, True)
        if not np.isfinite(val) or val < -1.0e20:
            return 1.0e28, np.zeros(2, dtype=np.float64)
        return -val, np.array([-100.0 * gu, -100.0 * gv], dtype=np.float64)

    lo = -lim / 100.0
    hi = lim / 100.0
    z0 = np.array([
        np.clip(u0 / 100.0, lo, hi),
        np.clip(v0 / 100.0, lo, hi),
    ], dtype=np.float64)

    res = minimize(
        fun, z0, method="L-BFGS-B", jac=True,
        bounds=[(lo, hi), (lo, hi)],
        options={"maxiter": maxit, "ftol": 1.0e-11, "gtol": 1.0e-7, "maxls": 8},
    )
    uu = float(np.clip(100.0 * res.x[0], -lim, lim))
    vv = float(np.clip(100.0 * res.x[1], -lim, lim))
    if not (np.isfinite(uu) and np.isfinite(vv)):
        return float(u0), float(v0)
    return uu, vv


def _optimise_subset(X0, Y0, t, w, dumax, sigf, lim):
    sw2 = float(w.sum()) ** 2 + 1.0e-30

    # Broad, smooth basin-finding stage.
    stc = _setup(64, 48.0, 7.5)
    vals = np.linspace(-dumax, dumax, 5)
    cand = []
    for uu in vals:
        for vv in vals:
            sc = _cm_eval(float(uu), float(vv), X0, Y0, t, w, sw2, stc, False)
            cand.append((sc, float(uu), float(vv)))
    cand.sort(key=lambda z: z[0], reverse=True)

    seeds = []
    for sc, uu, vv in cand:
        if sc < -1.0e20:
            continue
        if all((uu - a) ** 2 + (vv - b) ** 2 > 90.0 ** 2 for a, b in seeds):
            seeds.append((uu, vv))
        if len(seeds) >= 2:
            break
    if not seeds:
        seeds = [(0.0, 0.0)]

    # Medium scale resolves the main basin.
    stm = _setup(64, 40.0, 3.4)
    med = []
    for uu, vv in seeds:
        ru, rv = _lbfgs_cm(uu, vv, X0, Y0, t, w, sw2, stm, 6, lim)
        sc = _cm_eval(ru, rv, X0, Y0, t, w, sw2, stm, False)
        med.append((sc, ru, rv))
    med.sort(key=lambda z: z[0], reverse=True)

    # Fine scale gives the local sub-pixel alignment.
    stf = _setup(80, 40.0, sigf)
    fine_seeds = [(med[0][1], med[0][2])]
    if len(med) > 1 and med[1][0] > med[0][0] - 0.05 * abs(med[0][0]) - 1.0e-9:
        fine_seeds.append((med[1][1], med[1][2]))

    best_sc = _cm_eval(0.0, 0.0, X0, Y0, t, w, sw2, stf, False)
    best_u = 0.0
    best_v = 0.0

    for uu, vv in fine_seeds:
        ru, rv = _lbfgs_cm(uu, vv, X0, Y0, t, w, sw2, stf, 10, lim)
        sc = _cm_eval(ru, rv, X0, Y0, t, w, sw2, stf, False)
        if sc > best_sc:
            best_sc = sc
            best_u = ru
            best_v = rv

    if not (np.isfinite(best_u) and np.isfinite(best_v)):
        return 0.0, 0.0
    return best_u, best_v


def _stage(x, y, t, u, v, R, flat_frac, dumax, sig_cap):
    X = x - u * t
    Y = y - v * t
    rr = np.hypot(X, Y)

    Rs = float(R)
    for _ in range(4):
        sel = rr < Rs
        if np.sum(sel) >= 80:
            break
        Rs += 3.0
    if np.sum(sel) < 24:
        return 0.0, 0.0, 0

    Xs = X[sel]
    Ys = Y[sel]
    ts = t[sel]
    rr = rr[sel]

    flat = max(3.0, flat_frac * Rs)
    ws = _taper_abs(rr, flat, Rs)
    keep = ws > 1.0e-3
    if np.sum(keep) < 18:
        keep = ws > 0.0
    if np.sum(keep) < 8:
        return 0.0, 0.0, 0

    Xs = Xs[keep]
    Ys = Ys[keep]
    ts = ts[keep]
    ws = ws[keep]
    n = ts.size

    sw = float(ws.sum())
    swq = float(ws @ ws) + 1.0e-30
    neff = (sw * sw) / swq

    if neff > 420.0:
        sigf = 1.35
    elif neff > 260.0:
        sigf = 1.50
    elif neff > 160.0:
        sigf = 1.70
    elif neff > 90.0:
        sigf = 1.90
    else:
        sigf = 2.20
    sigf = max(sigf, sig_cap)

    du, dv = _optimise_subset(Xs, Ys, ts, ws, dumax, sigf, 700.0)
    return du, dv, n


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
    n = t.size

    if n < 6:
        return 0.0, 0.0

    u0, v0 = _pilot(x, y, t)
    if n < 45:
        return float(u0), float(v0)

    u, v = u0, v0

    # Wide, stable equivariant stage; then a tighter stage around the centre worldline.
    du, dv, c1 = _stage(x, y, t, u, v, 28.0, 0.58, 300.0, 2.15)
    if c1 >= 24 and np.isfinite(du) and np.isfinite(dv):
        step = np.hypot(du, dv)
        if step > 520.0:
            du *= 520.0 / step
            dv *= 520.0 / step
        u += du
        v += dv

    speed = np.hypot(u, v)
    if speed < 42.0:
        R2 = 22.5
        flat2 = 0.56
    elif speed < 110.0:
        R2 = 20.0
        flat2 = 0.55
    else:
        R2 = 17.0
        flat2 = 0.52

    du, dv, c2 = _stage(x, y, t, u, v, R2, flat2, 170.0, 1.35)
    if c2 >= 18 and np.isfinite(du) and np.isfinite(dv):
        step = np.hypot(du, dv)
        if step > 350.0:
            du *= 350.0 / step
            dv *= 350.0 / step
        u += du
        v += dv

    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)

    return float(np.clip(u, -800.0, 800.0)), float(np.clip(v, -800.0, 800.0))
