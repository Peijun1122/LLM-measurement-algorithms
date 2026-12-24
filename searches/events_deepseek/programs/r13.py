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


def _stage(N, L, sigma, taus, weights):
    N, L, h, g, k2 = _grid(N, L)
    G = np.exp(-0.5 * sigma * sigma * k2)
    ex = np.exp(-0.5 * (g * g)[None, :] / (1.0 * 1.0))
    # C is a mixture of centre Gaussians in warped coordinates.
    Cx = []
    for tau in taus:
        c = np.exp(-0.5 * (g * g) / (tau * tau))
        Cx.append(c)
    C = np.zeros((N, N), dtype=np.float64)
    for w, c in zip(weights, Cx):
        C += w * (c[:, None] * c[None, :])

    se2 = sigma * sigma + h * h / 6.0
    comps = []
    for w, tau in zip(weights, taus):
        D = 2.0 * tau * tau + se2
        P = (tau * tau) / (2.0 * np.pi * se2 * D)
        comps.append((float(w), float(P), float(D)))
    return (N, L, h, G, C, comps)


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
    return float(np.clip(u, -1200.0, 1200.0)), float(np.clip(v, -1200.0, 1200.0))


def _eval(u, v, x, y, t, pos, st, need_grad=False):
    N, L, h, G, C, comps = st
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
            return -1.0e300, 0.0, 0.0
        return -1.0e300

    ii = i[ok]
    jj = j[ok]
    aa = fa[ok]
    bb = fb[ok]
    tt = t[ok]
    pp = pos[ok].astype(np.float64)
    pn = 1.0 - pp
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

    for idx, ww in ((k, w00), (k + 1, w10), (k + N, w01), (k + N + 1, w11)):
        wp = ww * pp
        wn = ww * pn
        Ipos += np.bincount(idx, wp, minlength=M)
        Ineg += np.bincount(idx, wn, minlength=M)

    Ipos = Ipos.reshape(N, N)
    Ineg = Ineg.reshape(N, N)

    Ep = np.fft.irfft2(np.fft.rfft2(Ipos) * G, s=(N, N))
    En = np.fft.irfft2(np.fft.rfft2(Ineg) * G, s=(N, N))

    rr = Xo * Xo + Yo * Yo
    Jraw = float(np.sum(C * (Ep * Ep + En * En)))
    diag = np.zeros_like(rr)
    for w, P, D in comps:
        diag += (w * P) * np.exp(-rr / D)
    Jdiag = (h * h) * float(np.sum(diag))
    J = Jraw - Jdiag

    if not need_grad:
        if not np.isfinite(J):
            return -1.0e300
        return J

    Vp = 2.0 * np.fft.irfft2(np.fft.rfft2(C * Ep) * G, s=(N, N)).ravel()
    Vn = 2.0 * np.fft.irfft2(np.fft.rfft2(C * En) * G, s=(N, N)).ravel()

    k00 = k
    k10 = k + 1
    k01 = k + N
    k11 = k + N + 1

    isp = pp > 0.5
    v00 = np.where(isp, Vp[k00], Vn[k00])
    v10 = np.where(isp, Vp[k10], Vn[k10])
    v01 = np.where(isp, Vp[k01], Vn[k01])
    v11 = np.where(isp, Vp[k11], Vn[k11])

    tu = -(1.0 - bb) * v00 + (1.0 - bb) * v10 - bb * v01 + bb * v11
    tv = -(1.0 - aa) * v00 - aa * v10 + (1.0 - aa) * v01 + aa * v11

    gu = float(np.sum((-tt / h) * tu))
    gv = float(np.sum((-tt / h) * tv))

    # Derivative of the subtracted diagonal self-energy for every mixture component.
    if rr.size > 0:
        gdu = np.zeros_like(rr)
        gdv = np.zeros_like(rr)
        for w, P, D in comps:
            q = (h * h) * (w * P) * np.exp(-rr / D) * (2.0 / D)
            gdu += q * Xo * tt
            gdv += q * Yo * tt
        gu -= float(np.sum(gdu))
        gv -= float(np.sum(gdv))

    if not (np.isfinite(J) and np.isfinite(gu) and np.isfinite(gv)):
        return -1.0e300, 0.0, 0.0
    return J, gu, gv


def _optimise(u_start, v_start, x, y, t, pos, st, maxit, scale):
    def fun(z):
        u = 100.0 * z[0]
        v = 100.0 * z[1]
        val, gu, gv = _eval(u, v, x, y, t, pos, st, True)
        if val < -1.0e200:
            return 1.0e20, np.zeros(2, dtype=np.float64)
        return (-val * scale,
                np.array([-100.0 * gu * scale, -100.0 * gv * scale],
                         dtype=np.float64))

    z0 = np.array([
        np.clip(u_start / 100.0, -10.0, 10.0),
        np.clip(v_start / 100.0, -10.0, 10.0),
    ], dtype=np.float64)

    res = minimize(
        fun, z0, method="L-BFGS-B", jac=True,
        bounds=[(-10.0, 10.0), (-10.0, 10.0)],
        options={"maxiter": maxit, "ftol": 1.0e-11, "gtol": 1.0e-6,
                 "maxls": 8, "maxcor": 8},
    )
    u = 100.0 * float(res.x[0])
    v = 100.0 * float(res.x[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u_start), float(v_start)
    return float(np.clip(u, -1000.0, 1000.0)), float(np.clip(v, -1000.0, 1000.0))


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
    x = x[m]
    y = y[m]
    t = t[m]
    p = p[m]
    n = t.size

    if n < 8:
        return _ls(x, y, t)

    u_full, v_full = _ls(x, y, t)
    if n < 45:
        return u_full, v_full

    # A central raw seed helps in strongly uneven scenes; it is only a seed,
    # never part of the final objective.
    mc = (np.abs(x) < 16.0) & (np.abs(y) < 16.0)
    if int(np.sum(mc)) >= 24:
        u_cen, v_cen = _ls(x[mc], y[mc], t[mc])
    else:
        u_cen, v_cen = u_full, v_full

    pos = p > 0.0
    scale = 1.0 / max(float(n), 100.0)

    # Broad absolute grid: no dependence on a possibly leaky pilot.
    stc = _stage(48, 48.0, 8.0, (22.0, 12.0), (0.40, 0.60))
    vals = np.linspace(-600.0, 600.0, 7)
    coarse = []
    for uu in vals:
        for vv in vals:
            val = _eval(float(uu), float(vv), x, y, t, pos, stc, False)
            coarse.append((val, float(uu), float(vv)))
    coarse.sort(key=lambda z: z[0], reverse=True)

    seeds = []
    for _, uu, vv in coarse:
        if all((uu - a) ** 2 + (vv - b) ** 2 > 100.0 ** 2 for a, b in seeds):
            seeds.append((uu, vv))
        if len(seeds) >= 4:
            break
    for cand in ((u_full, v_full), (u_cen, v_cen), (0.0, 0.0)):
        if all((cand[0] - a) ** 2 + (cand[1] - b) ** 2 > 65.0 ** 2
               for a, b in seeds):
            seeds.append((float(cand[0]), float(cand[1])))
        if len(seeds) >= 6:
            break

    # Medium stage: localise around the centre while retaining a broad halo.
    stm = _stage(64, 40.0, 3.8, (16.0, 8.5), (0.35, 0.65))
    med = []
    for uu, vv in seeds:
        ru, rv = _optimise(uu, vv, x, y, t, pos, stm, 5, scale)
        sc = _eval(ru, rv, x, y, t, pos, stm, False)
        med.append((sc, ru, rv))
    med.sort(key=lambda z: z[0], reverse=True)

    md = []
    for sc, ru, rv in med:
        if all((ru - a) ** 2 + (rv - b) ** 2 > 35.0 ** 2 for _, a, b in md):
            md.append((sc, ru, rv))
        if len(md) >= 3:
            break
    if not md:
        return u_full, v_full

    speed0 = float(np.hypot(md[0][1], md[0][2]))

    # Final stage: mixture of a broad, a medium and (normally) a sharp centre weight.
    if n < 2200 or speed0 < 38.0:
        sigf = 2.15
        taus = (14.0, 9.0, 6.0)
        wts = (0.30, 0.40, 0.30)
    elif speed0 > 140.0:
        sigf = 1.85
        taus = (12.0, 6.2, 4.0)
        wts = (0.18, 0.42, 0.40)
    else:
        sigf = 1.95
        taus = (13.0, 6.8, 4.5)
        wts = (0.24, 0.43, 0.33)

    stf = _stage(80, 36.0, sigf, taus, wts)

    trials = [(md[0][1], md[0][2])]
    if len(md) > 1:
        trials.append((md[1][1], md[1][2]))
    if len(md) > 2 and md[2][0] > 0.70 * md[0][0]:
        trials.append((md[2][1], md[2][2]))

    best_sc = -1.0e300
    best_u, best_v = md[0][1], md[0][2]
    for uu, vv in trials:
        ru, rv = _optimise(uu, vv, x, y, t, pos, stf, 9, scale)
        sc = _eval(ru, rv, x, y, t, pos, stf, False)
        if sc > best_sc:
            best_sc = sc
            best_u, best_v = ru, rv

    ru, rv = _optimise(best_u, best_v, x, y, t, pos, stf, 5, scale)
    sc = _eval(ru, rv, x, y, t, pos, stf, False)
    if sc > best_sc:
        best_sc = sc
        best_u, best_v = ru, rv

    if not (np.isfinite(best_u) and np.isfinite(best_v)):
        return u_full, v_full
    return float(np.clip(best_u, -1000.0, 1000.0)), float(np.clip(best_v, -1000.0, 1000.0))
