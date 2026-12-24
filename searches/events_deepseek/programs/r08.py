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


def _setup(N, half, sig):
    h = 2.0 * half / N
    kx = (2.0 * np.pi * np.fft.rfftfreq(N, d=h))[None, :]
    ky = (2.0 * np.pi * np.fft.fftfreq(N, d=h))[:, None]
    G = np.exp(-0.5 * sig * sig * (kx * kx + ky * ky))
    return N, half, h, G


def _splat(X, Y, w, st):
    N, half, h, G = st
    a = (X + half) / h
    b = (Y + half) / h
    i = np.floor(a).astype(np.int64)
    j = np.floor(b).astype(np.int64)
    fa = a - i
    fb = b - j
    ok = (i >= 0) & (i < N - 1) & (j >= 0) & (j < N - 1)
    I = np.zeros(N * N, dtype=np.float64)
    if not np.any(ok):
        return I.reshape(N, N), ok, i, j, fa, fb
    ii = i[ok]
    jj = j[ok]
    aa = fa[ok]
    bb = fb[ok]
    ww = w[ok]
    k = jj * N + ii
    I += np.bincount(k, ww * (1.0 - aa) * (1.0 - bb), minlength=N * N)
    I += np.bincount(k + 1, ww * aa * (1.0 - bb), minlength=N * N)
    I += np.bincount(k + N, ww * (1.0 - aa) * bb, minlength=N * N)
    I += np.bincount(k + N + 1, ww * aa * bb, minlength=N * N)
    return I.reshape(N, N), ok, i, j, fa, fb


def _eval(u, v, x, y, t, w, sw2, st, need_grad=False):
    N, half, h, G = st
    X = x - u * t
    Y = y - v * t
    I, ok, i, j, fa, fb = _splat(X, Y, w, st)
    if not np.any(ok):
        if need_grad:
            return -1.0e30, 0.0, 0.0
        return -1.0e30

    E = np.fft.irfft2(np.fft.rfft2(I) * G, s=(N, N))
    val = h * h * float(np.sum(E * E)) / sw2
    if not need_grad:
        if not np.isfinite(val):
            return -1.0e30
        return val

    U = np.fft.irfft2(np.fft.rfft2(E) * G, s=(N, N))
    ii = i[ok]
    jj = j[ok]
    aa = fa[ok]
    bb = fb[ok]
    wo = w[ok]
    to = t[ok]

    h00 = U[jj, ii]
    h10 = U[jj, ii + 1]
    h01 = U[jj + 1, ii]
    h11 = U[jj + 1, ii + 1]

    term_u = -(1.0 - bb) * h00 + (1.0 - bb) * h10 - bb * h01 + bb * h11
    term_v = -(1.0 - aa) * h00 - aa * h10 + (1.0 - aa) * h01 + aa * h11

    c = -2.0 * h / sw2
    gu = c * float(np.sum(wo * to * term_u))
    gv = c * float(np.sum(wo * to * term_v))

    if not (np.isfinite(val) and np.isfinite(gu) and np.isfinite(gv)):
        return -1.0e30, 0.0, 0.0
    return val, gu, gv


def _fallback(x, y, t, w):
    sw = float(w.sum())
    if sw <= 1e-12 or x.size < 4:
        return 0.0, 0.0
    tb = float(w @ t) / sw
    xb = float(w @ x) / sw
    yb = float(w @ y) / sw
    tc = t - tb
    den = float(w @ (tc * tc))
    if den <= 1e-18:
        return 0.0, 0.0
    u = float((w @ (tc * (x - xb))) / den)
    v = float((w @ (tc * (y - yb))) / den)
    if not np.isfinite(u):
        u = 0.0
    if not np.isfinite(v):
        v = 0.0
    return float(np.clip(u, -850.0, 850.0)), float(np.clip(v, -850.0, 850.0))


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    # Exact locality: only the central 32 x 32 pixel block is ever used.
    m = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
        & (x >= -16.0) & (x < 16.0)
        & (y >= -16.0) & (y < 16.0)
    )
    x = x[m]
    y = y[m]
    t = t[m]
    n = t.size

    if n < 4:
        return 0.0, 0.0

    if n >= 1500:
        flat = 10.0
    elif n >= 500:
        flat = 11.0
    else:
        flat = 12.0

    w = _taper(x, flat, 15.95) * _taper(y, flat, 15.95)
    keep = w > 1.0e-5
    x = x[keep]
    y = y[keep]
    t = t[keep]
    w = w[keep]
    n = t.size

    if n < 6:
        return 0.0, 0.0

    u0, v0 = _fallback(x, y, t, w)
    if n < 30:
        return u0, v0

    if n >= 1200:
        sigf = 1.55
    elif n >= 400:
        sigf = 1.80
    elif n >= 150:
        sigf = 2.10
    else:
        sigf = 2.60

    sw = float(w.sum())
    sw2 = max(sw * sw, 1.0e-30)

    # Wide, cheap coarse search.
    stc = _setup(48, 48.0, 8.0)
    vals = np.arange(-600.0, 601.0, 150.0)
    coarse = []
    for uu in vals:
        for vv in vals:
            sc = _eval(float(uu), float(vv), x, y, t, w, sw2, stc, False)
            coarse.append((sc, float(uu), float(vv)))
    coarse.sort(key=lambda z: z[0], reverse=True)

    cands = [(u0, v0), (0.0, 0.0)]
    for _, uu, vv in coarse[:10]:
        if all((uu - cu) ** 2 + (vv - cv) ** 2 > 150.0 ** 2 for cu, cv in cands):
            cands.append((uu, vv))
        if len(cands) >= 4:
            break

    def opt(cu, cv, st, maxit):
        def fun(z):
            val, gu, gv = _eval(
                float(z[0]), float(z[1]), x, y, t, w, sw2, st, True
            )
            return -val, np.array([-gu, -gv], dtype=np.float64)

        res = minimize(
            fun,
            np.array([cu, cv], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-850.0, 850.0), (-850.0, 850.0)],
            options={"maxiter": maxit, "ftol": 1.0e-12, "gtol": 1.0e-8, "maxls": 12},
        )
        uu = float(np.clip(res.x[0], -850.0, 850.0))
        vv = float(np.clip(res.x[1], -850.0, 850.0))
        if not (np.isfinite(uu) and np.isfinite(vv)):
            return float(cu), float(cv)
        return uu, vv

    # Medium scale resolves a few-pixel basin without excessive local minima.
    stm = _setup(64, 48.0, 3.5)
    med = []
    for cu, cv in cands[:3]:
        uu, vv = opt(cu, cv, stm, 12)
        sc = _eval(uu, vv, x, y, t, w, sw2, stm, False)
        med.append((sc, uu, vv))
    med.sort(key=lambda z: z[0], reverse=True)

    # Fine scale; one extra basin is retained when it is close.
    stf = _setup(96, 48.0, sigf)
    best_sc = -1.0e30
    ub = med[0][1]
    vb = med[0][2]
    for _, cu, cv in med[:2]:
        uu, vv = opt(cu, cv, stf, 16)
        sc = _eval(uu, vv, x, y, t, w, sw2, stf, False)
        if sc > best_sc:
            best_sc = sc
            ub, vb = uu, vv

    if not (np.isfinite(ub) and np.isfinite(vb)):
        return u0, v0
    return float(np.clip(ub, -850.0, 850.0)), float(np.clip(vb, -850.0, 850.0))
