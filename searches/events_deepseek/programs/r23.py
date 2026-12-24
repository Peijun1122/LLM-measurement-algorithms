import numpy as np
from scipy.optimize import minimize

_CACHE = {}


def _grid(N, L):
    key = (N, L)
    if key in _CACHE:
        return _CACHE[key]
    h = 2.0 * L / N
    g = -L + np.arange(N, dtype=np.float64) * h
    kx = (2.0 * np.pi * np.fft.rfftfreq(N, d=h))[None, :]
    ky = (2.0 * np.pi * np.fft.fftfreq(N, d=h))[:, None]
    k2 = kx * kx + ky * ky
    _CACHE[key] = (N, L, h, g, k2)
    return _CACHE[key]


def _stage(N, L, sigma, tau):
    N, L, h, g, k2 = _grid(N, L)
    G = np.exp(-0.5 * sigma * sigma * k2)
    c = np.exp(-0.5 * (g * g) / (tau * tau))
    C = c[:, None] * c[None, :]
    se2 = sigma * sigma + h * h / 6.0
    D = 2.0 * tau * tau + se2
    P = (tau * tau) / (2.0 * np.pi * se2 * D)
    return (N, L, h, G, C, P, D)


def _ls(x, y, t):
    if t.size < 4:
        return 0.0, 0.0
    tc = t - t.mean()
    den = float(tc @ tc)
    if den <= 1e-18:
        return 0.0, 0.0
    u = float((tc @ x) / den)
    v = float((tc @ y) / den)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -1800.0, 1800.0)), float(np.clip(v, -1800.0, 1800.0))


def _pilot(x, y, t, n):
    u, v = _ls(x, y, t)
    if n < 16:
        return u, v, np.ones(n, dtype=np.float64)

    if n >= 6000:
        Rf = 12.0
    elif n >= 1800:
        Rf = 13.5
    elif n >= 500:
        Rf = 15.0
    elif n >= 260:
        Rf = 16.0
    else:
        Rf = 17.5

    # Wide-to-narrow iteratively reweighted regression.  Under an added
    # global velocity x -> x + d*t, both u and the residuals x - u*t are
    # exactly invariant in the shifted frame.
    for R in (24.0, 20.0, 1.60 * Rf, 1.20 * Rf, Rf):
        X = x - u * t
        Y = y - v * t
        u2 = (X * X + Y * Y) / (R * R)
        q = np.exp(-0.5 * np.minimum(u2, 700.0)) + 1.0e-5
        sw = float(q.sum())
        if sw <= 1.0e-12:
            break
        tm = float(q @ t) / sw
        xm = float(q @ x) / sw
        ym = float(q @ y) / sw
        dt = t - tm
        den = float(q @ (dt * dt))
        if den <= 1.0e-18:
            break
        nu = float(q @ (dt * (x - xm))) / den
        nv = float(q @ (dt * (y - ym))) / den
        if np.isfinite(nu) and np.isfinite(nv):
            u, v = nu, nv

    # Fixed event weights with a smooth, quartic-tailed centre support in
    # pilot-warped coordinates.  They do not depend on the candidate velocity.
    X = x - u * t
    Y = y - v * t
    u2 = (X * X + Y * Y) / (Rf * Rf)
    u2c = np.minimum(u2, 700.0)
    q = np.exp(-0.5 * u2c - 0.05 * u2c * u2c)
    q = np.maximum(q, 1.0e-6)
    if not np.all(np.isfinite(q)) or q.sum() < 3.0:
        q = np.ones(n, dtype=np.float64)
    return float(u), float(v), q


def _eval(u, v, x, y, t, s, pol, ew, st, need_grad=False):
    N, L, h, G, C, P, D = st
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
        return (-1.0e300, 0.0, 0.0) if need_grad else -1.0e300

    ii = i[ok]
    jj = j[ok]
    aa = fa[ok]
    bb = fb[ok]
    tt = t[ok]
    ss = s[ok]
    pp = pol[ok]
    ww = ew[ok]
    Xo = X[ok]
    Yo = Y[ok]

    M = N * N
    base = jj * N + ii + pp * M
    oma = 1.0 - aa
    omb = 1.0 - bb
    w00 = ww * (oma * omb)
    w10 = ww * (aa * omb)
    w01 = ww * (oma * bb)
    w11 = ww * (aa * bb)

    idx = np.concatenate((base, base + 1, base + N, base + N + 1))
    wcat = np.concatenate((w00, w10, w01, w11))
    scat = np.tile(ss, 4)

    ml = 2 * M
    I0 = np.bincount(idx, weights=wcat, minlength=ml)
    I1 = np.bincount(idx, weights=wcat * scat, minlength=ml)
    I2 = np.bincount(idx, weights=wcat * scat * scat, minlength=ml)

    I0 = I0.reshape(2, N, N)
    I1 = I1.reshape(2, N, N)
    I2 = I2.reshape(2, N, N)

    F0 = np.fft.rfft2(I0, axes=(-2, -1))
    F1 = np.fft.rfft2(I1, axes=(-2, -1))
    F2 = np.fft.rfft2(I2, axes=(-2, -1))
    D0 = np.fft.irfft2(F0 * G[None], s=(N, N), axes=(-2, -1))
    D1 = np.fft.irfft2(F1 * G[None], s=(N, N), axes=(-2, -1))
    D2 = np.fft.irfft2(F2 * G[None], s=(N, N), axes=(-2, -1))

    CON = 0.30
    Jt = float(np.sum(C[None] * (D0 * D2 - D1 * D1)))
    Ja = float(np.sum(C[None] * (D0 * D0)))
    rr = Xo * Xo + Yo * Yo
    Jdiag = (h * h) * P * float(np.sum((ww * ww) * np.exp(-rr / D)))
    J = Jt + CON * (Ja - Jdiag)
    if not need_grad:
        return J if np.isfinite(J) else -1.0e300

    Q0 = C[None] * (D2 + (2.0 * CON) * D0)
    Q1 = C[None] * (-2.0 * D1)
    Q2 = C[None] * D0
    A0 = np.fft.irfft2(
        np.fft.rfft2(Q0, axes=(-2, -1)) * G[None], s=(N, N), axes=(-2, -1)
    ).ravel()
    A1 = np.fft.irfft2(
        np.fft.rfft2(Q1, axes=(-2, -1)) * G[None], s=(N, N), axes=(-2, -1)
    ).ravel()
    A2 = np.fft.irfft2(
        np.fft.rfft2(Q2, axes=(-2, -1)) * G[None], s=(N, N), axes=(-2, -1)
    ).ravel()

    k00 = base
    k10 = base + 1
    k01 = base + N
    k11 = base + N + 1

    s2 = ss * ss
    v00 = A0[k00] + ss * A1[k00] + s2 * A2[k00]
    v10 = A0[k10] + ss * A1[k10] + s2 * A2[k10]
    v01 = A0[k01] + ss * A1[k01] + s2 * A2[k01]
    v11 = A0[k11] + ss * A1[k11] + s2 * A2[k11]

    tu = -(1.0 - bb) * v00 + (1.0 - bb) * v10 - bb * v01 + bb * v11
    tv = -(1.0 - aa) * v00 - aa * v10 + (1.0 - aa) * v01 + aa * v11

    gu = float(np.sum(ww * (-tt / h) * tu))
    gv = float(np.sum(ww * (-tt / h) * tv))

    cd = CON * (h * h) * P * (ww * ww) * np.exp(-rr / D) * (2.0 / D)
    gu -= float(np.sum(cd * Xo * tt))
    gv -= float(np.sum(cd * Yo * tt))

    if not (np.isfinite(J) and np.isfinite(gu) and np.isfinite(gv)):
        return -1.0e300, 0.0, 0.0
    return J, gu, gv


def _optimise(us, vs, x, y, t, s, pol, ew, st, maxit, scale):
    def fun(z):
        u = 100.0 * z[0]
        v = 100.0 * z[1]
        val, gu, gv = _eval(u, v, x, y, t, s, pol, ew, st, True)
        if val < -1.0e200:
            return 1.0e20, np.zeros(2, dtype=np.float64)
        return (-val * scale,
                np.array([-100.0 * gu * scale, -100.0 * gv * scale],
                         dtype=np.float64))

    z0 = np.array([
        np.clip(us / 100.0, -16.0, 16.0),
        np.clip(vs / 100.0, -16.0, 16.0)
    ], dtype=np.float64)
    res = minimize(
        fun, z0, method='L-BFGS-B', jac=True,
        bounds=[(-16.0, 16.0), (-16.0, 16.0)],
        options={'maxiter': maxit, 'ftol': 1.0e-11, 'gtol': 1.0e-6,
                 'maxls': 8, 'maxcor': 8},
    )
    u = 100.0 * float(res.x[0])
    v = 100.0 * float(res.x[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(us), float(vs)
    return (float(np.clip(u, -1600.0, 1600.0)),
            float(np.clip(v, -1600.0, 1600.0)))


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
    x, y, t, p = x[m], y[m], t[m], p[m]
    n = t.size
    if n < 8:
        return _ls(x, y, t)

    u_ls, v_ls = _ls(x, y, t)
    if n < 45:
        return u_ls, v_ls

    u0, v0, ew = _pilot(x, y, t, n)
    pol = (p > 0.0).astype(np.int64)
    Tm = float(np.abs(t).max()) + 1.0e-9
    s = t / Tm
    scale = 1.0 / max(float(n), 100.0)

    # Broad, exactly translation-equivariant search around the robust pilot.
    stc = _stage(48, 36.0, 6.0, 18.0)
    offs = (-600.0, -400.0, -200.0, 0.0, 200.0, 400.0, 600.0)
    coarse = []
    for du in offs:
        for dv in offs:
            uu, vv = u0 + du, v0 + dv
            val = _eval(uu, vv, x, y, t, s, pol, ew, stc, False)
            coarse.append((val, uu, vv))
    coarse.sort(key=lambda z: z[0], reverse=True)

    seeds = []
    for _, uu, vv in coarse:
        if all((uu - a) ** 2 + (vv - b) ** 2 > 110.0 ** 2
               for a, b in seeds):
            seeds.append((uu, vv))
        if len(seeds) >= 5:
            break
    if all((u0 - a) ** 2 + (v0 - b) ** 2 > 65.0 ** 2 for a, b in seeds):
        seeds.append((u0, v0))
    if not seeds:
        seeds = [(u0, v0)]

    stm = _stage(64, 36.0, 3.0, 13.5)
    med = []
    for uu, vv in seeds[:6]:
        ru, rv = _optimise(uu, vv, x, y, t, s, pol, ew, stm, 6, scale)
        sc = _eval(ru, rv, x, y, t, s, pol, ew, stm, False)
        med.append((sc, ru, rv))
    med.sort(key=lambda z: z[0], reverse=True)

    md = []
    for sc, ru, rv in med:
        if all((ru - a) ** 2 + (rv - b) ** 2 > 34.0 ** 2
               for _, a, b in md):
            md.append((sc, ru, rv))
        if len(md) >= 4:
            break
    if not md:
        return u_ls, v_ls

    # Event-count adaptation only; invariant to response/leak perturbations.
    if n >= 6000:
        tau_f, sigma_f = 9.2, 1.85
    elif n < 260:
        tau_f, sigma_f = 11.5, 1.95
    else:
        tau_f, sigma_f = 10.5, 1.90

    stf = _stage(88, 36.0, sigma_f, tau_f)

    trials = [(md[0][1], md[0][2])]
    for k in range(1, len(md)):
        sep2 = (md[k][1] - md[0][1]) ** 2 + (md[k][2] - md[0][2]) ** 2
        if sep2 > 36.0 ** 2 and md[k][0] > 0.55 * md[0][0]:
            trials.append((md[k][1], md[k][2]))
            if len(trials) >= 3:
                break

    best_sc = -1.0e300
    best_u, best_v = md[0][1], md[0][2]
    for uu, vv in trials:
        ru, rv = _optimise(uu, vv, x, y, t, s, pol, ew, stf, 9, scale)
        sc = _eval(ru, rv, x, y, t, s, pol, ew, stf, False)
        if sc > best_sc:
            best_sc = sc
            best_u, best_v = ru, rv

    ru, rv = _optimise(best_u, best_v, x, y, t, s, pol, ew, stf, 4, scale)
    sc = _eval(ru, rv, x, y, t, s, pol, ew, stf, False)
    if sc > best_sc:
        best_sc = sc
        best_u, best_v = ru, rv

    if not (np.isfinite(best_u) and np.isfinite(best_v)):
        return u_ls, v_ls
    return (float(np.clip(best_u, -1600.0, 1600.0)),
            float(np.clip(best_v, -1600.0, 1600.0)))
