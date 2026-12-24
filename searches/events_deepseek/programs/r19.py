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


def _stage(N, L, sigma, tau, R):
    N, L, h, g, k2 = _grid(N, L)
    G = np.exp(-0.5 * sigma * sigma * k2)
    c = np.exp(-0.5 * (g * g) / (tau * tau))
    C = c[:, None] * c[None, :]
    se2 = sigma * sigma + h * h / 6.0
    D = 2.0 * tau * tau + se2
    P = (tau * tau) / (2.0 * np.pi * se2 * D)
    invR2 = 1.0 / (R * R)
    return (N, L, h, G, C, P, D, invR2)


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


def _eval(u, v, x, y, t, pos, st, need_grad=False):
    N, L, h, G, C, P, D, invR2 = st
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
    pp = pos[ok]
    pn = ~pp
    Xo, Yo = X[ok], Y[ok]

    rr = Xo * Xo + Yo * Yo
    q = np.exp(-0.5 * rr * invR2)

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
        qw = ww * q
        Ipos += np.bincount(idx, qw * pp, minlength=M)
        Ineg += np.bincount(idx, qw * pn, minlength=M)

    Ipos = Ipos.reshape(N, N)
    Ineg = Ineg.reshape(N, N)
    Ep = np.fft.irfft2(np.fft.rfft2(Ipos) * G, s=(N, N))
    En = np.fft.irfft2(np.fft.rfft2(Ineg) * G, s=(N, N))

    Jraw = float(np.sum(C * (Ep * Ep + En * En)))
    Tdiag = (h * h) * P * np.exp(-rr / D)
    q2 = q * q
    Jdiag = float(np.sum(q2 * Tdiag))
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

    # derivative through the bilinear splatting position
    tu = -(1.0 - bb) * v00 + (1.0 - bb) * v10 - bb * v01 + bb * v11
    tv = -(1.0 - aa) * v00 - aa * v10 + (1.0 - aa) * v01 + aa * v11
    gu = float(np.sum(q * (-tt / h) * tu))
    gv = float(np.sum(q * (-tt / h) * tv))

    # derivative through the event weight q(X,Y)
    vint = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11
    dq_du = q * Xo * tt * invR2
    dq_dv = q * Yo * tt * invR2
    gu += float(np.sum(dq_du * vint))
    gv += float(np.sum(dq_dv * vint))

    # derivative of the weighted diagonal self-energy
    fac = 2.0 * (invR2 + 1.0 / D)
    diag = q2 * Tdiag * fac
    gu -= float(np.sum(diag * Xo * tt))
    gv -= float(np.sum(diag * Yo * tt))

    if not (np.isfinite(J) and np.isfinite(gu) and np.isfinite(gv)):
        return -1.0e300, 0.0, 0.0
    return J, gu, gv


def _optimise(us, vs, x, y, t, pos, st, maxit, scale):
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

    u0, v0 = _ls(x, y, t)
    if n < 45:
        return u0, v0

    pos = p > 0.0
    scale = 1.0 / max(float(n), 100.0)

    # Broad, exactly translation-equivariant intercept-pair search.
    stc = _stage(48, 36.0, 6.0, 28.0, 28.0)
    offs = (-600.0, -400.0, -200.0, 0.0, 200.0, 400.0, 600.0)
    coarse = []
    for du in offs:
        for dv in offs:
            uu, vv = u0 + du, v0 + dv
            val = _eval(uu, vv, x, y, t, pos, stc, False)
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

    # Medium intercept and pair-midpoint localisation.
    stm = _stage(64, 36.0, 3.0, 20.0, 18.0)
    med = []
    for uu, vv in seeds[:6]:
        ru, rv = _optimise(uu, vv, x, y, t, pos, stm, 6, scale)
        sc = _eval(ru, rv, x, y, t, pos, stm, False)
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
        return u0, v0

    # Event-count-adaptive intercept radius: dense scenes can localise
    # tightly around the centre worldline; sparse scenes stay broad.
    Rf = 14.5 * np.sqrt(1600.0 / max(float(n), 600.0))
    Rf = float(np.clip(Rf, 9.5, 16.0))
    tau_f = float(np.clip(1.35 * Rf + 1.0, 13.0, 23.0))
    sigma_f = float(np.clip(1.55 + 0.030 * Rf, 1.76, 2.05))
    stf = _stage(88, 36.0, sigma_f, tau_f, Rf)

    trials = [(md[0][1], md[0][2])]
    for k in range(1, len(md)):
        sep2 = (md[k][1] - md[0][1]) ** 2 + (md[k][2] - md[0][2]) ** 2
        if sep2 > 36.0 ** 2 and md[k][0] > 0.55 * md[0][0]:
            trials.append((md[k][1], md[k][2]))
            if len(trials) >= 4:
                break

    best_sc = -1.0e300
    best_u, best_v = md[0][1], md[0][2]
    for uu, vv in trials:
        ru, rv = _optimise(uu, vv, x, y, t, pos, stf, 9, scale)
        sc = _eval(ru, rv, x, y, t, pos, stf, False)
        if sc > best_sc:
            best_sc = sc
            best_u, best_v = ru, rv

    ru, rv = _optimise(best_u, best_v, x, y, t, pos, stf, 4, scale)
    sc = _eval(ru, rv, x, y, t, pos, stf, False)
    if sc > best_sc:
        best_sc = sc
        best_u, best_v = ru, rv

    if not (np.isfinite(best_u) and np.isfinite(best_v)):
        return u0, v0
    return (float(np.clip(best_u, -1600.0, 1600.0)),
            float(np.clip(best_v, -1600.0, 1600.0)))
