import numpy as np
from scipy.optimize import minimize


_HALF = 32.0


def _splat(X, Y, val, N, half):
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
    fx = np.fft.rfftfreq(N, d=h)
    ox = (2.0 * np.pi * fx)[None, :]
    oy = (2.0 * np.pi * fy)[:, None]
    G = np.exp(-0.5 * sig * sig * (ox * ox + oy * oy))
    gx = -_HALF + np.arange(N) * h
    gy = -_HALF + np.arange(N) * h
    W = np.exp(-0.5 * ((gx[None, :] / sw) ** 2 + (gy[:, None] / sw) ** 2))
    return (N, h, ox, oy, G, W)


def _eval(u, v, x, y, t, q, st, need_grad=False):
    N, h, ox, oy, G, W = st
    X = x - u * t
    Y = y - v * t

    I0 = _splat(X, Y, q, N, _HALF)
    F0 = np.fft.rfft2(I0)
    E = np.fft.irfft2(F0 * G, s=(N, N))
    J = float(np.sum(W * E * E))

    if not need_grad:
        return J

    I1 = _splat(X, Y, q * t, N, _HALF)
    F1 = np.fft.rfft2(I1)
    Du = np.fft.irfft2(F1 * G * (1j * ox), s=(N, N))
    Dv = np.fft.irfft2(F1 * G * (1j * oy), s=(N, N))
    gu = float(2.0 * np.sum(W * E * Du))
    gv = float(2.0 * np.sum(W * E * Dv))
    return J, gu, gv


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    # Exact locality: ignore everything outside the central 32x32 pixel block.
    m = (x >= -16.0) & (x < 16.0) & (y >= -16.0) & (y < 16.0)
    x = x[m]
    y = y[m]
    t = t[m]
    p = p[m]
    n = t.size
    if n < 8:
        return 0.0, 0.0

    tc = t - t.mean()
    den = float(tc @ tc) + 1e-18
    u0 = float((tc @ x) / den)
    v0 = float((tc @ y) / den)
    if not np.isfinite(u0) or abs(u0) > 800.0:
        u0 = 0.0
    if not np.isfinite(v0) or abs(v0) > 800.0:
        v0 = 0.0

    scale = 1.0 / np.sqrt(float(n))
    q_signed = p * scale
    q_abs = np.ones(n, dtype=np.float64) * scale

    # Coarse unsigned global search over velocities.
    st_c = _setup(64, 8.0, 13.0)
    vals = np.arange(-600.0, 601.0, 150.0)
    coarse = []
    for uu in vals:
        for vv in vals:
            jj = _eval(float(uu), float(vv), x, y, t, q_abs, st_c, False)
            coarse.append((jj, float(uu), float(vv)))
    coarse.sort(reverse=True)

    # Compare the best coarse basins, zero, and the centroid regression
    # using the signed medium-scale objective.
    st_m = _setup(96, 4.0, 12.0)
    cand = [(0.0, 0.0), (u0, v0)]
    for _, uu, vv in coarse[:4]:
        cand.append((uu, vv))
    best_c = (-1e300, 0.0, 0.0)
    for uu, vv in cand:
        jj = _eval(uu, vv, x, y, t, q_signed, st_m, False)
        if jj > best_c[0]:
            best_c = (jj, uu, vv)
    ub, vb = best_c[1], best_c[2]

    def opt(u_init, v_init, st, maxit):
        def fun(z):
            u = 100.0 * z[0]
            v = 100.0 * z[1]
            J, gu, gv = _eval(u, v, x, y, t, q_signed, st, True)
            if not np.isfinite(J) or not np.isfinite(gu) or not np.isfinite(gv):
                return 1e12, np.zeros(2)
            return -J, np.array([-100.0 * gu, -100.0 * gv])
        res = minimize(
            fun,
            np.array([u_init / 100.0, v_init / 100.0], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-8.0, 8.0), (-8.0, 8.0)],
            options={"maxiter": maxit, "ftol": 1e-12, "gtol": 1e-8, "maxls": 12},
        )
        return float(100.0 * res.x[0]), float(100.0 * res.x[1])

    ub, vb = opt(ub, vb, st_m, 12)

    st_f1 = _setup(128, 2.4, 11.0)
    ub, vb = opt(ub, vb, st_f1, 10)

    st_f2 = _setup(128, 1.6, 10.5)
    ub, vb = opt(ub, vb, st_f2, 10)

    # Small deterministic pattern refinement on the finest signed objective.
    bestJ = _eval(ub, vb, x, y, t, q_signed, st_f2, False)
    step = 12.0
    n_eval = 0
    while step >= 1.5 and n_eval < 40:
        dirs = (
            (step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step),
            (step, step), (step, -step), (-step, step), (-step, -step),
        )
        moved = False
        bj, bu, bv = bestJ, ub, vb
        for du, dv in dirs:
            uu = np.clip(ub + du, -800.0, 800.0)
            vv = np.clip(vb + dv, -800.0, 800.0)
            jj = _eval(uu, vv, x, y, t, q_signed, st_f2, False)
            n_eval += 1
            if jj > bj:
                bj, bu, bv = jj, uu, vv
                moved = True
        if moved:
            bestJ, ub, vb = bj, bu, bv
        else:
            step *= 0.5

    if not np.isfinite(ub) or not np.isfinite(vb):
        return 0.0, 0.0
    return float(ub), float(vb)
