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


def _stage(N, L, sigma, tau_a, tau_t, beta_t, con):
    N, L, h, g, k2 = _grid(N, L)
    G = np.exp(-0.5 * sigma * sigma * k2)
    gx = g[None, :]
    gy = g[:, None]
    r2 = gx * gx + gy * gy
    Ca = np.exp(-0.5 * r2 / (tau_a * tau_a))
    u2 = r2 / (tau_t * tau_t)
    Ct = np.exp(-0.5 * u2 - beta_t * u2 * u2)
    se2 = sigma * sigma + h * h / 6.0
    D = 2.0 * tau_a * tau_a + se2
    P = (tau_a * tau_a) / (2.0 * np.pi * se2 * D)
    return (N, L, h, G, Ca, Ct, P, D, con)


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


def _eval(u, v, x, y, t, s, pol, st, need_grad=False):
    N, L, h, G, Ca, Ct, P, D, con = st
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
    Xo = X[ok]
    Yo = Y[ok]

    M = N * N
    base = jj * N + ii + pp * M
    oma = 1.0 - aa
    omb = 1.0 - bb
    w00 = oma * omb
    w10 = aa * omb
    w01 = oma * bb
    w11 = aa * bb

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

    Jt = float(np.sum(Ct[None] * (D0 * D2 - D1 * D1)))
    Ja = float(np.sum(Ca[None] * (D0 * D0)))
    rr = Xo * Xo + Yo * Yo
    Jdiag = (h * h) * P * float(np.sum(np.exp(-rr / D)))
    J = Jt + con * (Ja - Jdiag)
    if not need_grad:
        return J if np.isfinite(J) else -1.0e300

    Q0 = Ct[None] * D2 + (2.0 * con) * Ca[None] * D0
    Q1 = -2.0 * Ct[None] * D1
    Q2 = Ct[None] * D0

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

    gu = float(np.sum((-tt / h) * tu))
    gv = float(np.sum((-tt / h) * tv))

    cd = con * (h * h) * P * np.exp(-rr / D) * (2.0 / D)
    gu -= float(np.sum(cd * Xo * tt))
    gv -= float(np.sum(cd * Yo * tt))

    if not (np.isfinite(J) and np.isfinite(gu) and np.isfinite(gv)):
        return -1.0e300, 0.0, 0.0
    return J, gu, gv


def _optimise(us, vs, x, y, t, s, pol, st, maxit, scale):
    def fun(z):
        u = 100.0 * z[0]
        v = 100.0 * z[1]
        val, gu, gv = _eval(u, v, x, y, t, s, pol, st, True)
        if val < -1.0e200:
            return 1.0e20, np.zeros(2, dtype=np.float64)
        return (-val * scale,
                np.array([-100.0 * gu * scale, -100.0 * gv * scale],
                         dtype=np.float64))

    z0 = np.array([
        np.clip(us / 100.0, -17.0, 17.0),
        np.clip(vs / 100.0, -17.0, 17.0)
    ], dtype=np.float64)
    res = minimize(
        fun, z0, method='L-BFGS-B', jac=True,
        bounds=[(-17.0, 17.0), (-17.0, 17.0)],
        options={'maxiter': maxit, 'ftol': 1.0e-11, 'gtol': 1.0e-6,
                 'maxls': 7, 'maxcor': 8},
    )
    u = 100.0 * float(res.x[0])
    v = 100.0 * float(res.x[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(us), float(vs)
    return (float(np.clip(u, -1700.0, 1700.0)),
            float(np.clip(v, -1700.0, 1700.0)))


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

    pol = (p > 0.0).astype(np.int64)
    Tm = float(np.abs(t).max()) + 1.0e-9
    s = t / Tm
    scale = 1.0 / max(float(n), 100.0)

    # Broad translation-equivariant search around the full-patch pilot.
    stc = _stage(40, 30.0, 6.0, 18.0, 18.0, 0.0, 0.30)
    offs = (-800.0, -533.3333, -266.6667, 0.0, 266.6667, 533.3333, 800.0)
    coarse = []
    for du in offs:
        for dv in offs:
            uu, vv = u0 + du, v0 + dv
            val = _eval(uu, vv, x, y, t, s, pol, stc, False)
            coarse.append((val, uu, vv))
    coarse.sort(key=lambda z: z[0], reverse=True)

    seeds = []
    for _, uu, vv in coarse:
        if all((uu - a) ** 2 + (vv - b) ** 2 > 110.0 ** 2
               for a, b in seeds):
            seeds.append((uu, vv))
        if len(seeds) >= 5:
            break
    if all((u0 - a) ** 2 + (v0 - b) ** 2 > 55.0 ** 2 for a, b in seeds):
        seeds.append((u0, v0))
    if not seeds:
        seeds = [(u0, v0)]

    # Medium stage: retain more alternative modes for uneven motion.
    stm = _stage(52, 30.0, 3.0, 13.0, 12.5, 0.02, 0.30)
    med = []
    for uu, vv in seeds[:6]:
        ru, rv = _optimise(uu, vv, x, y, t, s, pol, stm, 6, scale)
        sc = _eval(ru, rv, x, y, t, s, pol, stm, False)
        med.append((sc, ru, rv))
    med.sort(key=lambda z: z[0], reverse=True)

    md = []
    for sc, ru, rv in med:
        if all((ru - a) ** 2 + (rv - b) ** 2 > 26.0 ** 2
               for _, a, b in md):
            md.append((sc, ru, rv))
        if len(md) >= 6:
            break
    if not md:
        return u0, v0

    # Event-count adaptation only; invariant to response/leak perturbations.
    if n >= 6000:
        tau_t, beta_t, tau_a, sigma_f, con_f = 9.0, 0.100, 10.0, 1.78, 0.26
    elif n >= 1800:
        tau_t, beta_t, tau_a, sigma_f, con_f = 9.7, 0.075, 10.4, 1.84, 0.28
    elif n >= 260:
        tau_t, beta_t, tau_a, sigma_f, con_f = 10.4, 0.050, 10.9, 1.90, 0.30
    else:
        tau_t, beta_t, tau_a, sigma_f, con_f = 11.5, 0.030, 11.8, 1.96, 0.32

    stf = _stage(72, 30.0, sigma_f, tau_a, tau_t, beta_t, con_f)

    # Rank modes directly under the sharp final objective before refining.
    pre = []
    for _, ru, rv in md:
        sc = _eval(ru, rv, x, y, t, s, pol, stf, False)
        pre.append((sc, ru, rv))
    pre.sort(key=lambda z: z[0], reverse=True)

    best_sc = -1.0e300
    best_u, best_v = pre[0][1], pre[0][2]
    for _, uu, vv in pre[:3]:
        ru, rv = _optimise(uu, vv, x, y, t, s, pol, stf, 8, scale)
        sc = _eval(ru, rv, x, y, t, s, pol, stf, False)
        if sc > best_sc:
            best_sc = sc
            best_u, best_v = ru, rv

    ru, rv = _optimise(best_u, best_v, x, y, t, s, pol, stf, 3, scale)
    sc = _eval(ru, rv, x, y, t, s, pol, stf, False)
    if sc > best_sc:
        best_sc = sc
        best_u, best_v = ru, rv

    if not (np.isfinite(best_u) and np.isfinite(best_v)):
        return u0, v0
    return (float(np.clip(best_u, -1700.0, 1700.0)),
            float(np.clip(best_v, -1700.0, 1700.0)))
