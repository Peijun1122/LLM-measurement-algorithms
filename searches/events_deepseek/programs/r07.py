import numpy as np
from scipy.optimize import minimize


def _taper(v, a, b):
    av = np.abs(v)
    w = np.zeros_like(av)
    w[av <= a] = 1.0
    m = (av > a) & (av < b)
    if np.any(m):
        q = (av[m] - a) / (b - a)
        w[m] = 0.5 * (1.0 + np.cos(np.pi * q))
    return w


def _setup(N, L, sig, sw):
    h = 2.0 * L / N
    fx = np.fft.rfftfreq(N, d=h)
    fy = np.fft.fftfreq(N, d=h)
    ox = (2.0 * np.pi * fx)[None, :]
    oy = (2.0 * np.pi * fy)[:, None]
    G = np.exp(-0.5 * sig * sig * (ox * ox + oy * oy))
    gx = -L + np.arange(N, dtype=np.float64) * h
    gy = gx.copy()
    W = np.exp(-0.5 * ((gx[None, :] ** 2 + gy[:, None] ** 2) / (sw * sw)))
    # self-energy of a bilinearly splatted event after Gaussian smoothing
    seff2 = sig * sig + h * h / 6.0
    C = h * h / (4.0 * np.pi * seff2)
    return (N, L, h, sig, sw, G, W, C)


def _eval(u, v, x, y, t, w, w2, scale, st, need_grad=False):
    N, L, h, sig, sw, G, Wgrid, C = st
    X = x - u * t
    Y = y - v * t

    a = (X + L) / h
    b = (Y + L) / h
    i = np.floor(a).astype(np.int64)
    j = np.floor(b).astype(np.int64)
    fa = a - i
    fb = b - j
    ok = (i >= 0) & (i < N - 1) & (j >= 0) & (j < N - 1)
    if not np.any(ok):
        if need_grad:
            return -1.0e9, 0.0, 0.0
        return -1.0e9

    ii = i[ok]
    jj = j[ok]
    aa = fa[ok]
    bb = fb[ok]
    wo = w[ok]
    to = t[ok]
    Xo = X[ok]
    Yo = Y[ok]

    k = jj * N + ii
    I = np.zeros(N * N, dtype=np.float64)
    I += np.bincount(k, wo * (1.0 - aa) * (1.0 - bb), minlength=N * N)
    I += np.bincount(k + 1, wo * aa * (1.0 - bb), minlength=N * N)
    I += np.bincount(k + N, wo * (1.0 - aa) * bb, minlength=N * N)
    I += np.bincount(k + N + 1, wo * aa * bb, minlength=N * N)
    I = I.reshape(N, N)

    E = np.fft.irfft2(np.fft.rfft2(I) * G, s=(N, N))
    J = float(np.sum(Wgrid * E * E))

    # Remove the candidate-dependent self-energy introduced by the window.
    sw2 = sw * sw
    Wev = np.exp(-0.5 * (Xo * Xo + Yo * Yo) / sw2)
    w2o = w2[ok]
    self_term = C * float(np.sum(w2o * Wev))
    Jx = J - self_term

    if not need_grad:
        return float(Jx * scale)

    H = np.fft.irfft2(np.fft.rfft2(Wgrid * E) * G, s=(N, N))
    h00 = H[jj, ii]
    h10 = H[jj, ii + 1]
    h01 = H[jj + 1, ii]
    h11 = H[jj + 1, ii + 1]

    # Exact derivative of the bilinear splat with respect to grid coordinates.
    term_u = -(1.0 - bb) * h00 + (1.0 - bb) * h10 - bb * h01 + bb * h11
    term_v = -(1.0 - aa) * h00 - aa * h10 + (1.0 - aa) * h01 + aa * h11

    gu = -(2.0 / h) * float(np.sum(wo * to * term_u))
    gv = -(2.0 / h) * float(np.sum(wo * to * term_v))

    # Subtracted self-energy has its own derivative.
    gu -= C * float(np.sum(w2o * Wev * Xo * to / sw2))
    gv -= C * float(np.sum(w2o * Wev * Yo * to / sw2))

    return float(Jx * scale), float(gu * scale), float(gv * scale)


def _fallback(x, y, t, w):
    sw = float(w.sum())
    if sw <= 1e-12 or x.size < 4:
        return 0.0, 0.0
    tbar = float(w @ t) / sw
    xbar = float(w @ x) / sw
    ybar = float(w @ y) / sw
    tc = t - tbar
    den = float(w @ (tc * tc))
    if den <= 1e-18:
        return 0.0, 0.0
    u = float((w @ (tc * (x - xbar))) / den)
    v = float((w @ (tc * (y - ybar))) / den)
    if not np.isfinite(u):
        u = 0.0
    if not np.isfinite(v):
        v = 0.0
    return float(np.clip(u, -900.0, 900.0)), float(np.clip(v, -900.0, 900.0))


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    m = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
        & (x > -16.0) & (x < 16.0) & (y > -16.0) & (y < 16.0)
    )
    x = x[m]
    y = y[m]
    t = t[m]
    if t.size < 6:
        return 0.0, 0.0

    rw = _taper(x, 13.0, 15.9) * _taper(y, 13.0, 15.9)
    keep = rw > 1e-5
    x = x[keep]
    y = y[keep]
    t = t[keep]
    w = rw[keep]
    n = t.size

    if n < 6:
        return 0.0, 0.0

    u0, v0 = _fallback(x, y, t, w)
    if n < 60:
        return u0, v0

    w2 = w * w
    sumw = float(w.sum())
    scale = 1.0 / (sumw * sumw + 1e-30)

    # Coarse stage: wide blur and wide window make the velocity basin broad.
    stc = _setup(64, 48.0, 6.5, 23.0)

    vals = (-500.0, -250.0, 0.0, 250.0, 500.0)
    scored = []
    for uu in vals:
        for vv in vals:
            sc = _eval(float(uu), float(vv), x, y, t, w, w2, scale, stc, False)
            scored.append((sc, float(uu), float(vv)))
    sc0 = _eval(u0, v0, x, y, t, w, w2, scale, stc, False)
    scored.append((sc0, u0, v0))
    scored.sort(key=lambda z: z[0], reverse=True)

    cands = []
    for _, uu, vv in scored:
        if all((uu - cu) ** 2 + (vv - cv) ** 2 > 120.0 ** 2 for cu, cv in cands):
            cands.append((uu, vv))
        if len(cands) >= 3:
            break
    if not cands:
        cands = [(u0, v0), (0.0, 0.0)]

    stm = _setup(96, 48.0, 3.2, 15.0)
    stf = _setup(96, 48.0, 1.9, 10.5)

    def opt(cu, cv, st, maxit):
        def fun(z):
            u = 100.0 * z[0]
            v = 100.0 * z[1]
            val, gu, gv = _eval(u, v, x, y, t, w, w2, scale, st, True)
            if not (np.isfinite(val) and np.isfinite(gu) and np.isfinite(gv)):
                return 1.0e9, np.zeros(2, dtype=np.float64)
            return -val, np.array([-100.0 * gu, -100.0 * gv], dtype=np.float64)

        res = minimize(
            fun,
            np.array([cu / 100.0, cv / 100.0], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-9.0, 9.0), (-9.0, 9.0)],
            options={"maxiter": maxit, "ftol": 1e-11, "gtol": 1e-7, "maxls": 6},
        )
        uu = float(np.clip(100.0 * res.x[0], -900.0, 900.0))
        vv = float(np.clip(100.0 * res.x[1], -900.0, 900.0))
        if not (np.isfinite(uu) and np.isfinite(vv)):
            return float(cu), float(cv)
        return uu, vv

    med = []
    for cu, cv in cands:
        uu, vv = opt(cu, cv, stm, 6)
        sc = _eval(uu, vv, x, y, t, w, w2, scale, stm, False)
        med.append((sc, uu, vv))
    med.sort(key=lambda z: z[0], reverse=True)

    ub, vb = med[0][1], med[0][2]
    ub, vb = opt(ub, vb, stf, 10)

    if not (np.isfinite(ub) and np.isfinite(vb)):
        return u0, v0
    return float(np.clip(ub, -900.0, 900.0)), float(np.clip(vb, -900.0, 900.0))
