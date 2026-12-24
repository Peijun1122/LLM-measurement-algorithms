import numpy as np
from scipy.optimize import minimize

_HALF = 32.0


def _splat_real(X, Y, val, N, half):
    h = 2.0 * half / N
    a = (X + half) / h
    b = (Y + half) / h
    i = np.floor(a).astype(np.int64)
    j = np.floor(b).astype(np.int64)
    fa = a - i
    fb = b - j
    ok = (i >= 0) & (i < N - 1) & (j >= 0) & (j < N - 1)
    out = np.zeros(N * N, dtype=np.float64)
    if not np.any(ok):
        return out.reshape(N, N)
    i = i[ok]
    j = j[ok]
    fa = fa[ok]
    fb = fb[ok]
    v = val[ok]
    k = j * N + i
    idx = np.concatenate((k, k + 1, k + N, k + N + 1))
    ww = np.concatenate((
        v * (1.0 - fa) * (1.0 - fb),
        v * fa * (1.0 - fb),
        v * (1.0 - fa) * fb,
        v * fa * fb,
    ))
    out = np.bincount(idx, ww, minlength=N * N)
    return out.reshape(N, N)


def _setup(N, sig, sw):
    h = 2.0 * _HALF / N
    fy = np.fft.fftfreq(N, d=h)
    fx = np.fft.fftfreq(N, d=h)
    ox = (2.0 * np.pi * fx)[None, :]
    oy = (2.0 * np.pi * fy)[:, None]
    G = np.exp(-0.5 * sig * sig * (ox * ox + oy * oy))
    gc = -_HALF + np.arange(N) * h
    W = np.exp(-0.5 * ((gc[None, :] / sw) ** 2 + (gc[:, None] / sw) ** 2))
    return (N, h, ox, oy, G, W, sw, sig)


def _eval(u, v, x, y, t, vp, vn, st, need_grad=False):
    N, h, ox, oy, G, W, sw, sig = st
    X = x - u * t
    Y = y - v * t

    I = _splat_real(X, Y, vp, N, _HALF) + 1j * _splat_real(X, Y, vn, N, _HALF)
    E = np.fft.ifft2(np.fft.fft2(I) * G)
    J = float(np.sum(W * (E.real * E.real + E.imag * E.imag)))

    sw2 = sw * sw
    We = np.exp(-0.5 * (X * X + Y * Y) / sw2)
    M = float(We.sum())
    if M < 1e-12:
        if need_grad:
            return -1e9, 0.0, 0.0
        return -1e9

    F = J / (M + 1e-12)
    if not need_grad:
        return F

    I1 = _splat_real(X, Y, vp * t, N, _HALF) + 1j * _splat_real(X, Y, vn * t, N, _HALF)
    F1 = np.fft.fft2(I1) * G
    Du = np.fft.ifft2(F1 * (1j * ox))
    Dv = np.fft.ifft2(F1 * (1j * oy))

    Ec = np.conj(E)
    gu = 2.0 * float(np.real(np.sum(W * Ec * Du)))
    gv = 2.0 * float(np.real(np.sum(W * Ec * Dv)))
    gMu = float(np.sum(We * X * t) / sw2)
    gMv = float(np.sum(We * Y * t) / sw2)

    den = M * M + 1e-24
    gFu = (gu * M - J * gMu) / den
    gFv = (gv * M - J * gMv) / den
    return F, gFu, gFv


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    # Exact locality: only the central 32 x 32 pixel block can contribute.
    m = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
        & (x >= -16.0) & (x < 16.0) & (y >= -16.0) & (y < 16.0)
    )
    x = x[m]
    y = y[m]
    t = t[m]
    p = p[m]
    n = t.size

    if n < 4:
        return 0.0, 0.0

    tc = t - t.mean()
    den_t = float(tc @ tc) + 1e-18
    u0 = float((tc @ x) / den_t)
    v0 = float((tc @ y) / den_t)
    if not np.isfinite(u0):
        u0 = 0.0
    if not np.isfinite(v0):
        v0 = 0.0
    u0 = float(np.clip(u0, -700.0, 700.0))
    v0 = float(np.clip(v0, -700.0, 700.0))

    if n < 12:
        return u0, v0

    scale = 1.0 / np.sqrt(float(n))
    vp = (p > 0.0).astype(np.float64) * scale
    vn = 1.0 - (p > 0.0).astype(np.float64)
    vn *= scale

    # Broad, nearly global coarse search over velocity.
    stc = _setup(64, 7.0, 15.0)
    vals = np.arange(-600.0, 601.0, 150.0)
    coarse = []
    for uu in vals:
        for vv in vals:
            sc = _eval(float(uu), float(vv), x, y, t, vp, vn, stc, False)
            coarse.append((sc, float(uu), float(vv)))
    coarse.sort(reverse=True)

    candidates = [(0.0, 0.0), (u0, v0)]
    for _, uu, vv in coarse[:3]:
        candidates.append((uu, vv))

    def opt(ui, vi, st, maxit):
        def fun(z):
            u = 100.0 * z[0]
            v = 100.0 * z[1]
            F, gu, gv = _eval(u, v, x, y, t, vp, vn, st, True)
            if not (np.isfinite(F) and np.isfinite(gu) and np.isfinite(gv)):
                return 1e9, np.zeros(2)
            return -1000.0 * F, np.array([-1000.0 * gu * 100.0, -1000.0 * gv * 100.0])

        res = minimize(
            fun,
            np.array([ui / 100.0, vi / 100.0], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-7.5, 7.5), (-7.5, 7.5)],
            options={"maxiter": maxit, "ftol": 1e-13, "gtol": 1e-9, "maxls": 15},
        )
        return float(np.clip(100.0 * res.x[0], -750.0, 750.0)), float(np.clip(100.0 * res.x[1], -750.0, 750.0))

    # Medium scale: compare several basins of the normalised local sharpness.
    stm = _setup(96, 4.0, 12.0)
    best = (-1e300, 0.0, 0.0)
    for cu, cv in candidates:
        ru, rv = opt(cu, cv, stm, 14)
        sc = _eval(ru, rv, x, y, t, vp, vn, stm, False)
        if sc > best[0]:
            best = (sc, ru, rv)
    ub, vb = best[1], best[2]

    # Finer scale, then localised adaptive scale.
    st1 = _setup(96, 2.8, 11.5)
    ub, vb = opt(ub, vb, st1, 12)

    if n < 120:
        sigf, swf = 3.0, 13.0
    elif n < 400:
        sigf, swf = 2.5, 12.0
    elif n < 1200:
        sigf, swf = 2.0, 11.0
    else:
        sigf, swf = 1.8, 10.0

    stf = _setup(128, sigf, swf)
    ub, vb = opt(ub, vb, stf, 14)

    # Deterministic small pattern refinement on the exact final objective.
    bestF = _eval(ub, vb, x, y, t, vp, vn, stf, False)
    for step in (8.0, 4.0, 2.0, 1.0):
        dirs = (
            (step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step),
            (step, step), (step, -step), (-step, step), (-step, -step),
        )
        for _ in range(2):
            bj, bu, bv = bestF, ub, vb
            for du, dv in dirs:
                uu = float(np.clip(ub + du, -750.0, 750.0))
                vv = float(np.clip(vb + dv, -750.0, 750.0))
                jj = _eval(uu, vv, x, y, t, vp, vn, stf, False)
                if jj > bj:
                    bj, bu, bv = jj, uu, vv
            if bj <= bestF + 1e-14:
                break
            bestF, ub, vb = bj, bu, bv

    if not (np.isfinite(ub) and np.isfinite(vb)):
        return 0.0, 0.0
    return float(ub), float(vb)
