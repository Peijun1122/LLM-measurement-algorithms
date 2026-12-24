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
    P = tau * tau / (2.0 * np.pi * se2 * D)
    return (N, L, h, G, C, D, P)


def _fallback(x, y, t):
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
    return float(np.clip(u, -1500.0, 1500.0)), float(np.clip(v, -1500.0, 1500.0))


def _eval(u, v, x, y, t, pos, st, need_grad=False):
    N, L, h, G, C, D, P = st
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
    pp = pos[ok]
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
        Ipos += np.bincount(idx, ww * pp, minlength=M)
        Ineg += np.bincount(idx, ww * (~pp), minlength=M)

    Ipos = Ipos.reshape(N, N)
    Ineg = Ineg.reshape(N, N)

    Ep = np.fft.irfft2(np.fft.rfft2(Ipos) * G, s=(N, N))
    En = np.fft.irfft2(np.fft.rfft2(Ineg) * G, s=(N, N))

    # self-energy of bilinearly splatted events after Gaussian smoothing
    rr = Xo * Xo + Yo * Yo
    diag = P * np.exp(-rr / D)
    Jraw = float(np.sum(C * (Ep * Ep + En * En)))
    Jdiag = (h * h) * float(np.sum(diag))
    J = Jraw - Jdiag

    if not need_grad:
        if not np.isfinite(J):
            return -1.0e300
        return J

    Vp = 2.0 * np.fft.irfft2(np.fft.rfft2(C * Ep) * G, s=(N, N))
    Vn = 2.0 * np.fft.irfft2(np.fft.rfft2(C * En) * G, s=(N, N))
    Vp = Vp.ravel()
    Vn = Vn.ravel()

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

    gu = float(np.sum((-tt / h) * tu))
    gv = float(np.sum((-tt / h) * tv))

    # derivative of the subtracted diagonal self-energy
    cd = (h * h) * diag
    gu -= float(np.sum(cd * (2.0 * Xo * tt / D)))
    gv -= float(np.sum(cd * (2.0 * Yo * tt / D)))

    if not (np.isfinite(J) and np.isfinite(gu) and np.isfinite(gv)):
        return -1.0e300, 0.0, 0.0
    return J, gu, gv


def _optimise(u0, v0, x, y, t, pos, st, du_start, dv_start, maxit, scale):
    def fun(z):
        du = 100.0 * z[0]
        dv = 100.0 * z[1]
        val, gu, gv = _eval(u0 + du, v0 + dv, x, y, t, pos, st, True)
        if val < -1.0e200:
            return 1.0e20, np.zeros(2, dtype=np.float64)
        return -val * scale, np.array([-100.0 * gu * scale, -100.0 * gv * scale],
                                     dtype=np.float64)

    z0 = np.array([np.clip(du_start / 100.0, -16.0, 16.0),
                   np.clip(dv_start / 100.0, -16.0, 16.0)], dtype=np.float64)

    res = minimize(
        fun, z0, method="L-BFGS-B", jac=True,
        bounds=[(-16.0, 16.0), (-16.0, 16.0)],
        options={"maxiter": maxit, "ftol": 1.0e-12, "gtol": 1.0e-7,
                 "maxls": 12, "maxcor": 10},
    )
    du = 100.0 * float(res.x[0])
    dv = 100.0 * float(res.x[1])
    if not (np.isfinite(du) and np.isfinite(dv)):
        return float(du_start), float(dv_start)
    return du, dv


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
        return _fallback(x, y, t)

    u0, v0 = _fallback(x, y, t)
    if n < 40:
        return u0, v0

    pos = p > 0.0
    scale = 1.0 / max(float(n), 100.0)

    # Coarse: wide support and broad blur to find the centre-local velocity basin.
    stc = _stage(48, 36.0, 6.0, 18.0)
    offs = (-400.0, -200.0, 0.0, 200.0, 400.0)
    coarse = []
    for du in offs:
        for dv in offs:
            val = _eval(u0 + du, v0 + dv, x, y, t, pos, stc, False)
            coarse.append((val, float(du), float(dv)))
    coarse.sort(key=lambda z: z[0], reverse=True)

    seeds = []
    for _, du, dv in coarse:
        if all((du - a) ** 2 + (dv - b) ** 2 > 150.0 ** 2 for a, b in seeds):
            seeds.append((du, dv))
        if len(seeds) >= 3:
            break
    if not seeds:
        seeds = [(0.0, 0.0)]

    # Medium: localise the pair midpoint around the centre worldline.
    stm = _stage(64, 36.0, 3.0, 13.5)
    med = []
    for du, dv in seeds:
        ru, rv = _optimise(u0, v0, x, y, t, pos, stm, du, dv, 7, scale)
        val = _eval(u0 + ru, v0 + rv, x, y, t, pos, stm, False)
        med.append((val, ru, rv))
    med.sort(key=lambda z: z[0], reverse=True)

    # Fine: sharp same-polarity pair coherence near the centre.
    stf = _stage(96, 36.0, 1.9, 10.5)
    best_val = -1.0e300
    best_du = med[0][1]
    best_dv = med[0][2]

    trials = [(med[0][1], med[0][2])]
    if len(med) > 1:
        if (med[1][1] - med[0][1]) ** 2 + (med[1][2] - med[0][2]) ** 2 > 50.0 ** 2:
            if med[1][0] > -1.0e200:
                trials.append((med[1][1], med[1][2]))

    for du, dv in trials:
        ru, rv = _optimise(u0, v0, x, y, t, pos, stf, du, dv, 12, scale)
        val = _eval(u0 + ru, v0 + rv, x, y, t, pos, stf, False)
        if val > best_val:
            best_val = val
            best_du = ru
            best_dv = rv

    u = u0 + best_du
    v = v0 + best_dv
    if not (np.isfinite(u) and np.isfinite(v)):
        return u0, v0
    return float(np.clip(u, -1500.0, 1500.0)), float(np.clip(v, -1500.0, 1500.0))
