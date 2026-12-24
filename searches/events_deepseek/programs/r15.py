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


def _taper1(s):
    a = np.abs(s)
    w = np.ones_like(a)
    w[a >= 31.5] = 0.0
    m = (a > 23.0) & (a < 31.5)
    if np.any(m):
        q = (a[m] - 23.0) / 8.5
        w[m] = 0.5 * (1.0 + np.cos(np.pi * q))
    return w


def _raw_weight(x, y):
    return _taper1(x) * _taper1(y)


def _wls(x, y, t, w=None):
    if t.size < 4:
        return 0.0, 0.0
    if w is None:
        w = np.ones_like(t)
    sw = float(np.sum(w))
    if sw <= 1e-12:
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
    return float(np.clip(u, -1500.0, 1500.0)), float(np.clip(v, -1500.0, 1500.0))


def _centre_pilot(x, y, t, q):
    u_full, v_full = _wls(x, y, t, q)
    mc = (np.abs(x) < 15.7) & (np.abs(y) < 15.7)
    if int(np.sum(mc)) >= 24:
        u_c, v_c = _wls(x[mc], y[mc], t[mc])
    else:
        u_c, v_c = u_full, v_full
    # Motion-compensated selection of trajectories passing the patch centre.
    u_p, v_p = u_c, v_c
    for _ in range(2):
        X = x - u_p * t
        Y = y - v_p * t
        m = (np.abs(X) < 18.0) & (np.abs(Y) < 18.0) & (q > 1e-4)
        if int(np.sum(m)) < 24:
            break
        ww = q[m]
        un, vn = _wls(x[m], y[m], t[m], ww)
        if np.hypot(un - u_p, vn - v_p) < 1.0:
            u_p, v_p = un, vn
            break
        u_p, v_p = un, vn
    return u_full, v_full, u_c, v_c, u_p, v_p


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

    ii = i[ok]
    jj = j[ok]
    aa = fa[ok]
    bb = fb[ok]
    tt = t[ok]
    qq = q[ok]
    pp = pos[ok]
    pn = ~pp
    Xo = X[ok]
    Yo = Y[ok]

    M = N * N
    k = jj * N + ii
    oma = 1.0 - aa
    omb = 1.0 - bb
    w00 = oma * omb
    w10 = aa * omb
    w01 = oma * bb
    w11 = aa * bb

    Ipos = np.zeros(M, dtype=np.float64)
    Ineg = np.zeros(M, dtype=np.float64)
    for idx, ww in ((k, w00), (k + 1, w10), (k + N, w01),
                    (k + N + 1, w11)):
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

    k00 = k
    k10 = k + 1
    k01 = k + N
    k11 = k + N + 1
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

    z0 = np.array([
        np.clip(us / 100.0, -15.0, 15.0),
        np.clip(vs / 100.0, -15.0, 15.0)
    ], dtype=np.float64)
    res = minimize(
        fun, z0, method="L-BFGS-B", jac=True,
        bounds=[(-15.0, 15.0), (-15.0, 15.0)],
        options={"maxiter": maxit, "ftol": 1.0e-11, "gtol": 1.0e-6,
                 "maxls": 8, "maxcor": 8},
    )
    u = 100.0 * float(res.x[0])
    v = 100.0 * float(res.x[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(us), float(vs)
    return float(np.clip(u, -1500.0, 1500.0)), float(np.clip(v, -1500.0, 1500.0))


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
    x, y, t, p = x[m], y[m], t[m], p[m]
    if t.size < 8:
        return _wls(x, y, t)

    q_all = _raw_weight(x, y)
    sel = q_all > 1.0e-4
    x, y, t, p = x[sel], y[sel], t[sel], p[sel]
    q = q_all[sel]
    n = t.size
    if n < 8:
        return _wls(x, y, t)

    u_full, v_full, u_cen, v_cen, u_p, v_p = _centre_pilot(x, y, t, q)
    if n < 45:
        return float(u_p), float(v_p)

    pos = p > 0.0
    n_eff = float(np.sum(q * q))
    scale = 1.0 / max(float(np.sum(q)), 100.0)

    # Coarse seeding around the motion-compensated centre pilot.
    stc = _stage(48, 40.0, 8.0, 22.0)
    offs = (-500.0, -250.0, 0.0, 250.0, 500.0)
    coarse = []
    for du in offs:
        for dv in offs:
            uu = u_p + du
            vv = v_p + dv
            val = _eval(uu, vv, x, y, t, q, pos, stc, False)
            coarse.append((val, uu, vv))
    coarse.sort(key=lambda z: z[0], reverse=True)

    seeds = []
    for _, uu, vv in coarse:
        if all((uu - a) ** 2 + (vv - b) ** 2 > 115.0 ** 2
               for a, b in seeds):
            seeds.append((uu, vv))
        if len(seeds) >= 4:
            break
    for cand in ((u_p, v_p), (u_cen, v_cen), (u_full, v_full)):
        if all((cand[0] - a) ** 2 + (cand[1] - b) ** 2 > 60.0 ** 2
               for a, b in seeds):
            seeds.append((float(cand[0]), float(cand[1])))
        if len(seeds) >= 6:
            break
    if not seeds:
        seeds = [(u_p, v_p)]

    # Medium localisation.
    stm = _stage(56, 38.0, 3.8, 13.5)
    med = []
    for uu, vv in seeds:
        ru, rv = _optimise(uu, vv, x, y, t, q, pos, stm, 5, scale)
        sc = _eval(ru, rv, x, y, t, q, pos, stm, False)
        med.append((sc, ru, rv))
    med.sort(key=lambda z: z[0], reverse=True)

    md = []
    for sc, ru, rv in med:
        if all((ru - a) ** 2 + (rv - b) ** 2 > 38.0 ** 2
               for _, a, b in md):
            md.append((sc, ru, rv))
        if len(md) >= 3:
            break
    if not md:
        return float(u_p), float(v_p)

    speed = float(np.hypot(md[0][1], md[0][2]))
    spread = 0.0
    if len(md) > 1:
        spread = float(np.hypot(md[1][1] - md[0][1],
                                md[1][2] - md[0][2]))

    # Sparse/slow patches need a broader centre weight for split stability;
    # dense, fast or multi-mode patches need a sharper local centre.
    if n_eff < 150.0:
        sigf, tauf = 2.65, 13.2
    elif n_eff < 330.0:
        sigf, tauf = 2.20, 11.4
    elif speed < 38.0:
        sigf, tauf = 2.08, 11.0
    elif speed > 120.0 or spread > 90.0:
        sigf, tauf = 1.88, 8.7
    else:
        sigf, tauf = 1.90, 9.6

    stf = _stage(72, 37.0, sigf, tauf)

    trials = [(md[0][1], md[0][2])]
    if len(md) > 1 and md[1][0] > 0.58 * md[0][0]:
        trials.append((md[1][1], md[1][2]))
    if len(md) > 2 and md[2][0] > 0.72 * md[0][0]:
        trials.append((md[2][1], md[2][2]))

    best_sc = -1.0e300
    best_u, best_v = md[0][1], md[0][2]
    for uu, vv in trials:
        ru, rv = _optimise(uu, vv, x, y, t, q, pos, stf, 10, scale)
        sc = _eval(ru, rv, x, y, t, q, pos, stf, False)
        if sc > best_sc:
            best_sc = sc
            best_u, best_v = ru, rv

    ru, rv = _optimise(best_u, best_v, x, y, t, q, pos, stf, 4, scale)
    sc = _eval(ru, rv, x, y, t, q, pos, stf, False)
    if sc > best_sc:
        best_sc = sc
        best_u, best_v = ru, rv

    if not (np.isfinite(best_u) and np.isfinite(best_v)):
        return float(u_p), float(v_p)
    return (float(np.clip(best_u, -1500.0, 1500.0)),
            float(np.clip(best_v, -1500.0, 1500.0)))
