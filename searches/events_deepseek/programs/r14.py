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


def _central_weight(x, y):
    # Zero at 15.6 and beyond, flat in the central region.  This makes
    # outer-patch events irrelevant while retaining trajectories through centre.
    def w1(s):
        a = np.abs(s)
        w = np.zeros_like(a)
        w[a <= 13.2] = 1.0
        m = (a > 13.2) & (a < 15.6)
        if np.any(m):
            q = (a[m] - 13.2) / 2.4
            w[m] = 0.5 * (1.0 + np.cos(np.pi * q))
        return w
    return w1(x) * w1(y)


def _weighted_ls(x, y, t, w):
    sw = float(w.sum())
    if sw <= 1e-12 or x.size < 4:
        return 0.0, 0.0
    tb = float((w @ t) / sw)
    xb = float((w @ x) / sw)
    yb = float((w @ y) / sw)
    tc = t - tb
    den = float(w @ (tc * tc))
    if den <= 1e-18:
        return 0.0, 0.0
    u = float((w * tc) @ (x - xb) / den)
    v = float((w * tc) @ (y - yb) / den)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -1200.0, 1200.0)), float(np.clip(v, -1200.0, 1200.0))


def _eval(u, v, x, y, t, q, pos, st, need_grad=False):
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

    ii, jj = i[ok], j[ok]
    aa, bb = fa[ok], fb[ok]
    tt = t[ok]
    qq = q[ok]
    pp = pos[ok]
    pn = ~pp
    Xo, Yo = X[ok], Y[ok]

    M = N * N
    k = jj * N + ii
    oma, omb = 1.0 - aa, 1.0 - bb
    w00, w10 = oma * omb, aa * omb
    w01, w11 = oma * bb, aa * bb

    Ipos = np.zeros(M, dtype=np.float64)
    Ineg = np.zeros(M, dtype=np.float64)
    for idx, ww in ((k, w00), (k + 1, w10), (k + N, w01), (k + N + 1, w11)):
        qw = ww * qq
        Ipos += np.bincount(idx, qw * pp, minlength=M)
        Ineg += np.bincount(idx, qw * pn, minlength=M)

    Ipos = Ipos.reshape(N, N)
    Ineg = Ineg.reshape(N, N)
    Ep = np.fft.irfft2(np.fft.rfft2(Ipos) * G, s=(N, N))
    En = np.fft.irfft2(np.fft.rfft2(Ineg) * G, s=(N, N))

    rr = Xo * Xo + Yo * Yo
    Jraw = float(np.sum(C * (Ep * Ep + En * En)))
    Jdiag = (h * h) * P * float(np.sum((qq * qq) * np.exp(-rr / D)))
    J = Jraw - Jdiag
    if not need_grad:
        return J if np.isfinite(J) else -1.0e300

    Vp = 2.0 * np.fft.irfft2(np.fft.rfft2(C * Ep) * G, s=(N, N)).ravel()
    Vn = 2.0 * np.fft.irfft2(np.fft.rfft2(C * En) * G, s=(N, N)).ravel()

    k00, k10, k01, k11 = k, k + 1, k + N, k + N + 1
    v00 = np.where(pp, Vp[k00], Vn[k00])
    v10 = np.where(pp, Vp[k10], Vn[k10])
    v01 = np.where(pp, Vp[k01], Vn[k01])
    v11 = np.where(pp, Vp[k11], Vn[k11])

    tu = -(1.0 - bb) * v00 + (1.0 - bb) * v10 - bb * v01 + bb * v11
    tv = -(1.0 - aa) * v00 - aa * v10 + (1.0 - aa) * v01 + aa * v11
    gu = float(np.sum(qq * (-tt / h) * tu))
    gv = float(np.sum(qq * (-tt / h) * tv))

    cd = (h * h) * P * (qq * qq) * np.exp(-rr / D) * (2.0 / D)
    gu -= float(np.sum(cd * Xo * tt))
    gv -= float(np.sum(cd * Yo * tt))

    if not (np.isfinite(J) and np.isfinite(gu) and np.isfinite(gv)):
        return -1.0e300, 0.0, 0.0
    return J, gu, gv


def _optimise(us, vs, x, y, t, q, pos, st, maxit, scale):
    def fun(z):
        u = 100.0 * z[0]
        v = 100.0 * z[1]
        val, gu, gv = _eval(u, v, x, y, t, q, pos, st, True)
        if val < -1.0e200:
            return 1.0e20, np.zeros(2, dtype=np.float64)
        return (-val * scale,
                np.array([-100.0 * gu * scale, -100.0 * gv * scale],
                         dtype=np.float64))

    z0 = np.array([np.clip(us / 100.0, -13.0, 13.0),
                   np.clip(vs / 100.0, -13.0, 13.0)], dtype=np.float64)
    res = minimize(
        fun, z0, method="L-BFGS-B", jac=True,
        bounds=[(-13.0, 13.0), (-13.0, 13.0)],
        options={"maxiter": maxit, "ftol": 1.0e-11, "gtol": 1.0e-6,
                 "maxls": 8, "maxcor": 8},
    )
    u = 100.0 * float(res.x[0])
    v = 100.0 * float(res.x[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(us), float(vs)
    return float(np.clip(u, -1200.0, 1200.0)), float(np.clip(v, -1200.0, 1200.0))


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
    x, y, t, p = x[m], y[m], t[m], p[m]
    if t.size < 8:
        return 0.0, 0.0

    q_all = _central_weight(x, y)
    sel = q_all > 1.0e-4
    x, y, t, p = x[sel], y[sel], t[sel], p[sel]
    q = q_all[sel]
    n = t.size
    if n < 8:
        return 0.0, 0.0

    u0, v0 = _weighted_ls(x, y, t, q)
    if n < 45:
        return u0, v0

    pos = p > 0.0
    n_eff = float(np.sum(q * q))
    scale = 1.0 / max(float(np.sum(q)), 100.0)

    # Coarse absolute modes relative to the translation-equivariant pilot.
    stc = _stage(32, 50.0, 8.0, 22.0)
    offs = (-600.0, -300.0, 0.0, 300.0, 600.0)
    coarse = []
    for du in offs:
        for dv in offs:
            uu, vv = u0 + du, v0 + dv
            val = _eval(uu, vv, x, y, t, q, pos, stc, False)
            coarse.append((val, uu, vv))
    coarse.sort(key=lambda z: z[0], reverse=True)

    seeds = []
    for _, uu, vv in coarse:
        if all((uu - a) ** 2 + (vv - b) ** 2 > 130.0 ** 2 for a, b in seeds):
            seeds.append((uu, vv))
        if len(seeds) >= 3:
            break
    if not seeds:
        seeds = [(u0, v0)]

    # Medium localisation.
    stm = _stage(48, 40.0, 4.0, 15.0)
    med = []
    for uu, vv in seeds:
        ru, rv = _optimise(uu, vv, x, y, t, q, pos, stm, 5, scale)
        sc = _eval(ru, rv, x, y, t, q, pos, stm, False)
        med.append((sc, ru, rv))
    med.sort(key=lambda z: z[0], reverse=True)

    md = []
    for sc, ru, rv in med:
        if all((ru - a) ** 2 + (rv - b) ** 2 > 45.0 ** 2 for _, a, b in md):
            md.append((sc, ru, rv))
        if len(md) >= 2:
            break
    if not md:
        return u0, v0

    speed = float(np.hypot(md[0][1], md[0][2]))
    if n_eff < 90.0:
        sigf, tauf = 3.30, 14.0
    elif n_eff < 190.0:
        sigf, tauf = 2.85, 12.2
    elif n_eff < 380.0:
        sigf, tauf = 2.40, 10.7
    elif speed < 42.0:
        sigf, tauf = 2.25, 11.0
    elif n_eff < 850.0:
        sigf, tauf = 2.05, 9.0
    else:
        sigf, tauf = 1.85, 7.8

    stf = _stage(64, 34.0, sigf, tauf)

    trials = [(md[0][1], md[0][2])]
    if len(md) > 1 and md[1][0] > 0.62 * md[0][0]:
        trials.append((md[1][1], md[1][2]))

    best_sc = -1.0e300
    best_u, best_v = md[0][1], md[0][2]
    for uu, vv in trials:
        ru, rv = _optimise(uu, vv, x, y, t, q, pos, stf, 9, scale)
        sc = _eval(ru, rv, x, y, t, q, pos, stf, False)
        if sc > best_sc:
            best_sc = sc
            best_u, best_v = ru, rv

    if not (np.isfinite(best_u) and np.isfinite(best_v)):
        return u0, v0
    return float(np.clip(best_u, -1200.0, 1200.0)), float(np.clip(best_v, -1200.0, 1200.0))
