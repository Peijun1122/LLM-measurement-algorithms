import numpy as np
from scipy.optimize import minimize


def _taper(x, a, b):
    ax = np.abs(x)
    W = np.zeros_like(x)
    m0 = ax <= a
    W[m0] = 1.0
    m1 = (ax > a) & (ax < b)
    if np.any(m1):
        q = (ax[m1] - a) / (b - a)
        W[m1] = 0.5 * (1.0 + np.cos(np.pi * q))
    return W


def _setup(N, sig, sw, half):
    h = 2.0 * half / N
    fx = np.fft.rfftfreq(N, d=h)
    fy = np.fft.fftfreq(N, d=h)
    ox = (2.0 * np.pi * fx)[None, :]
    oy = (2.0 * np.pi * fy)[:, None]
    G = np.exp(-0.5 * sig * sig * (ox * ox + oy * oy))
    gc = -half + np.arange(N, dtype=np.float64) * h
    Wg = np.exp(-0.5 * ((gc[None, :] ** 2 + gc[:, None] ** 2) / (sw * sw)))
    return (N, h, half, ox, oy, G, Wg)


def _splat(X, Y, val, st):
    N, h, half = st[0], st[1], st[2]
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


def _eval(u, v, bins, st, need_grad=False):
    N, h, half, ox, oy, G, Wg = st

    Es = []
    Us = []
    Vs = []
    rel = []
    norms = []

    for xb, yb, tb, wb, twb, rb in bins:
        X = xb - u * tb
        Y = yb - v * tb
        I = _splat(X, Y, wb, st)
        F = np.fft.rfft2(I) * G
        E = np.fft.irfft2(F, s=(N, N))
        En = float(np.sum(Wg * E * E))
        Es.append(E)
        rel.append(rb)
        norms.append(En)
        if need_grad:
            Iu = _splat(X, Y, twb, st)
            Fu = np.fft.rfft2(Iu) * G * (1j * ox)
            Du = np.fft.irfft2(Fu, s=(N, N))
            Fv = np.fft.rfft2(Iu) * G * (1j * oy)
            Dv = np.fft.irfft2(Fv, s=(N, N))
            Us.append(Du)
            Vs.append(Dv)

    nb = len(Es)
    score = 0.0
    gu = 0.0
    gv = 0.0
    total_pw = 0.0
    tiny = 1e-18

    for b in range(nb):
        Eb = Es[b]
        Enb = norms[b]
        if Enb <= tiny:
            continue
        for c in range(b + 1, nb):
            Ec = Es[c]
            Enc = norms[c]
            if Enc <= tiny:
                continue
            pw = rel[b] * rel[c]
            if pw <= 0.0:
                continue
            A = float(np.sum(Wg * Eb * Ec))
            s = np.sqrt(Enb * Enc) + 1e-30
            corr = A / s
            total_pw += pw
            score += pw * corr

            if need_grad:
                Ub = Us[b]
                Vb = Vs[b]
                Uc = Us[c]
                Vc = Vs[c]

                gAu = float(np.sum(Wg * (Ub * Ec + Eb * Uc)))
                gAv = float(np.sum(Wg * (Vb * Ec + Eb * Vc)))
                dEnbu = 2.0 * float(np.sum(Wg * Eb * Ub))
                dEncu = 2.0 * float(np.sum(Wg * Ec * Uc))
                dEnbv = 2.0 * float(np.sum(Wg * Eb * Vb))
                dEncv = 2.0 * float(np.sum(Wg * Ec * Vc))

                dcu = gAu / s - 0.5 * corr * (dEnbu / Enb + dEncu / Enc)
                dcv = gAv / s - 0.5 * corr * (dEnbv / Enb + dEncv / Enc)
                gu += pw * dcu
                gv += pw * dcv

    if total_pw <= 1e-12:
        if need_grad:
            return -1e9, 0.0, 0.0
        return -1e9

    score /= total_pw
    if not need_grad:
        return score

    gu /= total_pw
    gv /= total_pw
    if not (np.isfinite(score) and np.isfinite(gu) and np.isfinite(gv)):
        return -1e9, 0.0, 0.0
    return score, gu, gv


def _fallback(x, y, t, w):
    sw = float(w.sum())
    if sw <= 1e-12 or x.size < 4:
        return 0.0, 0.0
    tbar = float(w @ t) / sw
    xbar = float(w @ x) / sw
    ybar = float(w @ y) / sw
    tc = t - tbar
    den = float(w @ (tc * tc))
    if den <= 1e-18:
        return 0.0, 0.0
    u = float((w @ (tc * (x - xbar))) / den)
    v = float((w @ (tc * (y - ybar))) / den)
    if not np.isfinite(u):
        u = 0.0
    if not np.isfinite(v):
        v = 0.0
    return float(np.clip(u, -750.0, 750.0)), float(np.clip(v, -750.0, 750.0))


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    m = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
        & (x > -16.0) & (x < 16.0) & (y > -16.0) & (y < 16.0)
    )
    x = x[m]
    y = y[m]
    t = t[m]
    if t.size < 8:
        return 0.0, 0.0

    wx = _taper(x, 11.5, 15.8)
    wy = _taper(y, 11.5, 15.8)
    w = wx * wy
    keep = w > 1e-5
    x = x[keep]
    y = y[keep]
    t = t[keep]
    w = w[keep]
    n = t.size

    if n < 24:
        return _fallback(x, y, t, w)

    u0, v0 = _fallback(x, y, t, w)

    B = 2 if n < 180 else 4
    bi = np.clip(
        np.floor((t + 0.025) / 0.050 * B).astype(np.int64),
        0, B - 1
    )

    bins = []
    for b in range(B):
        mb = bi == b
        cnt = int(np.sum(mb))
        if cnt < 4:
            continue
        xb = x[mb]
        yb = y[mb]
        tb = t[mb]
        wb = w[mb]
        twb = wb * tb
        rb = min(1.0, cnt / 30.0)
        bins.append((xb, yb, tb, wb, twb, rb))

    if len(bins) < 2:
        return _fallback(x, y, t, w)

    if n < 200:
        sw = 13.0
        sigf = 2.5
    elif n < 600:
        sw = 12.0
        sigf = 2.2
    elif n < 1500:
        sw = 11.0
        sigf = 1.9
    else:
        sw = 10.0
        sigf = 1.75

    # Broad unsigned correlation search.
    stc = _setup(32, 7.0, sw + 2.5, 40.0)
    vals = np.arange(-600.0, 601.0, 150.0)
    coarse = []
    for uu in vals:
        for vv in vals:
            sc = _eval(float(uu), float(vv), bins, stc, False)
            coarse.append((sc, float(uu), float(vv)))
    coarse.sort(key=lambda z: z[0], reverse=True)

    cands = [(u0, v0), (0.0, 0.0)]
    for _, uu, vv in coarse[:6]:
        cands.append((uu, vv))

    uniq = []
    for c in cands:
        if all((c[0] - d[0]) ** 2 + (c[1] - d[1]) ** 2 > 100.0 ** 2 for d in uniq):
            uniq.append(c)

    stm = _setup(48, 4.0, sw, 38.0)
    scored = []
    for uu, vv in uniq[:8]:
        sc = _eval(uu, vv, bins, stm, False)
        scored.append((sc, uu, vv))
    scored.sort(key=lambda z: z[0], reverse=True)

    def opt(ui, vi, st, maxit):
        def fun(z):
            u = 100.0 * z[0]
            v = 100.0 * z[1]
            sc, gu, gv = _eval(u, v, bins, st, True)
            if not np.isfinite(sc):
                return 1e6, np.zeros(2, dtype=np.float64)
            return -sc, np.array([-100.0 * gu, -100.0 * gv], dtype=np.float64)

        res = minimize(
            fun,
            np.array([ui / 100.0, vi / 100.0], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-7.5, 7.5), (-7.5, 7.5)],
            options={
                "maxiter": maxit,
                "ftol": 1e-11,
                "gtol": 1e-7,
                "maxls": 10,
            },
        )
        uu = float(np.clip(100.0 * res.x[0], -750.0, 750.0))
        vv = float(np.clip(100.0 * res.x[1], -750.0, 750.0))
        if not (np.isfinite(uu) and np.isfinite(vv)):
            return float(ui), float(vi)
        return uu, vv

    med = []
    for _, uu, vv in scored[:2]:
        ru, rv = opt(uu, vv, stm, 7)
        sc = _eval(ru, rv, bins, stm, False)
        med.append((sc, ru, rv))
    med.sort(key=lambda z: z[0], reverse=True)

    stf = _setup(64, sigf, sw, 36.0)
    final = []
    for _, uu, vv in med[:2]:
        ru, rv = opt(uu, vv, stf, 9)
        sc = _eval(ru, rv, bins, stf, False)
        final.append((sc, ru, rv))
    final.sort(key=lambda z: z[0], reverse=True)

    best_sc, ub, vb = final[0]

    # Small deterministic polish on the exact final objective.
    step = 1.5
    dirs = (
        (step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step),
        (step, step), (step, -step), (-step, step), (-step, -step),
    )
    for _ in range(2):
        bj, bu, bv = best_sc, ub, vb
        for du, dv in dirs:
            uu = float(np.clip(ub + du, -750.0, 750.0))
            vv = float(np.clip(vb + dv, -750.0, 750.0))
            sc = _eval(uu, vv, bins, stf, False)
            if sc > bj + 1e-12:
                bj, bu, bv = sc, uu, vv
        if bj <= best_sc + 1e-12:
            break
        best_sc, ub, vb = bj, bu, bv

    if not (np.isfinite(ub) and np.isfinite(vb)):
        return 0.0, 0.0
    return float(ub), float(vb)
