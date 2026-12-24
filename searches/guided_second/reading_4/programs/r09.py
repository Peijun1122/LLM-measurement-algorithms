import numpy as np
from scipy import ndimage as nd

_A9 = np.array([ [1.0, x, y, x*x, x*y, y*y]
                 for y in (-1, 0, 1) for x in (-1, 0, 1) ], float)
_PINV9 = np.linalg.pinv(_A9).astype(np.float32)


def _prep(I, G):
    H = np.asarray(I, float) - np.asarray(G, float)
    return (nd.gaussian_filter(H, 0.7, mode='nearest')
            - nd.gaussian_filter(H, 3.0, mode='nearest'))


def _vp3(l, m, r):
    d = l - 2.0 * m + r
    rng = d < -1e-8
    dd = np.where(rng, d, -1.0)
    out = 0.5 * (l - r) / dd
    out = np.where(rng, np.clip(out, -0.6, 0.6), 0.0)
    return out


def _measure(X, Y, W, shifts, sig2):
    n = X.shape[0]
    n2 = n * n
    h = W // 2
    S = len(shifts)
    sh = np.asarray(shifts, int)
    step = float(sh[1] - sh[0])

    mx = nd.uniform_filter(X, W, mode='constant', cval=0.0)
    vx = nd.uniform_filter(X * X, W, mode='constant', cval=0.0) - mx * mx
    np.maximum(vx, 0.0, out=vx)
    my = nd.uniform_filter(Y, W, mode='constant', cval=0.0)
    vy = nd.uniform_filter(Y * Y, W, mode='constant', cval=0.0) - my * my
    np.maximum(vy, 0.0, out=vy)

    reg = 0.12 * sig2 + 1e-12
    vol = np.full((S, S, n, n), -10.0, dtype=np.float32)
    P = np.zeros((n, n), dtype=np.float32)

    for iy, dy in enumerate(sh):
        dy = int(dy)
        if dy >= 0:
            ya0, ya1, yb0, yb1 = 0, n - dy, dy, n
        else:
            ya0, ya1, yb0, yb1 = -dy, n, 0, n + dy
        y0 = max(h, h - dy)
        y1 = min(n - h, n - h - dy)
        if y1 <= y0:
            continue
        for ix, dx in enumerate(sh):
            dx = int(dx)
            if dx >= 0:
                xa0, xa1, xb0, xb1 = 0, n - dx, dx, n
            else:
                xa0, xa1, xb0, xb1 = -dx, n, 0, n + dx
            x0 = max(h, h - dx)
            x1 = min(n - h, n - h - dx)
            if x1 <= x0:
                continue

            P.fill(0.0)
            P[ya0:ya1, xa0:xa1] = (
                X[ya0:ya1, xa0:xa1] * Y[yb0:yb1, xb0:xb1]
            )
            cr = nd.uniform_filter(P, W, mode='constant', cval=0.0)
            cr = cr[y0:y1, x0:x1]
            mxs = mx[y0:y1, x0:x1]
            mys = my[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            vxs = vx[y0:y1, x0:x1]
            vys = vy[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            num = cr - mxs * mys
            den = np.sqrt((vxs + reg) * (vys + reg)) + 1e-9
            c = np.clip(num / den, -1.0, 1.0)
            vol[iy, ix, y0:y1, x0:x1] = c.astype(np.float32)

    Cf = vol.reshape(S * S, n2)
    pidx = np.arange(n2)
    yy = pidx // n
    xx = pidx - yy * n
    k0 = np.argmax(Cf, axis=0)
    iy0 = k0 // S
    ix0 = k0 % S

    def sym_at(iya, ixa):
        valid = (iya >= 0) & (iya < S) & (ixa >= 0) & (ixa < S)
        iyc = np.clip(iya, 0, S - 1)
        ixc = np.clip(ixa, 0, S - 1)
        kc = iyc * S + ixc
        dy = sh[iyc]
        dx = sh[ixc]
        qy = yy - dy
        qx = xx - dx
        qok = (qy >= 0) & (qy < n) & (qx >= 0) & (qx < n)
        qidx = np.clip(qy, 0, n - 1) * n + np.clip(qx, 0, n - 1)
        v1 = Cf[kc, pidx]
        v2 = Cf[kc, qidx]
        good = valid & qok & (v1 > -5.0) & (v2 > -5.0)
        return np.where(good, v1 + v2, np.float32(-10.0))

    # Search a small neighbourhood of the forward peak for the symmetric peak.
    best = np.full(n2, -10.0, dtype=np.float32)
    biy = np.zeros(n2, dtype=np.int32)
    bix = np.zeros(n2, dtype=np.int32)
    for oy in (-2, -1, 0, 1, 2):
        for ox in (-2, -1, 0, 1, 2):
            sv = sym_at(iy0 + oy, ix0 + ox)
            better = sv > best
            if np.any(better):
                best[better] = sv[better]
                biy[better] = np.clip(iy0 + oy, 0, S - 1)[better]
                bix[better] = np.clip(ix0 + ox, 0, S - 1)[better]

    vals = []
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            vals.append(sym_at(biy + oy, bix + ox))
    vals = np.stack(vals, axis=0)
    peak = vals[4]
    valid_peak = peak > 0.20

    coef = _PINV9 @ vals
    b, c = coef[1], coef[2]
    d, e, f = coef[3], coef[4], coef[5]
    det = 4.0 * d * f - e * e
    good_q = (valid_peak & (d < -1e-5) & (f < -1e-5) & (det > 1e-8)
              & np.isfinite(b) & np.isfinite(c) & np.isfinite(d)
              & np.isfinite(e) & np.isfinite(f))
    oxq = np.zeros(n2, dtype=np.float32)
    oyq = np.zeros(n2, dtype=np.float32)
    ddet = np.where(good_q, det, 1.0)
    oxq[good_q] = (-(2.0 * f * b - e * c) / ddet)[good_q]
    oyq[good_q] = (-(-e * b + 2.0 * d * c) / ddet)[good_q]
    oxq = np.clip(oxq, -0.75, 0.75)
    oyq = np.clip(oyq, -0.75, 0.75)

    # Separable fallback where the 3x3 curvature is not negative definite.
    need = valid_peak & (~good_q)
    lft, rgt = vals[3], vals[5]
    top, bot = vals[1], vals[7]
    nbok = (lft > -5.0) & (rgt > -5.0) & (top > -5.0) & (bot > -5.0)
    ox1 = _vp3(lft, peak, rgt)
    oy1 = _vp3(top, peak, bot)
    oxq[need & nbok] = ox1[need & nbok]
    oyq[need & nbok] = oy1[need & nbok]

    ures = (sh[bix] + oxq * step).reshape(n, n)
    vres = (sh[biy] + oyq * step).reshape(n, n)

    q = np.maximum(peak - 0.15, 0.0)
    tex = 0.25 + np.clip((vx.ravel() + vy.ravel()) / (4.0 * sig2 + 1e-9), 0.0, 2.0)
    wt = np.where(valid_peak, (q ** 4) * tex, 0.0).astype(np.float32)
    return ures.astype(np.float32), vres.astype(np.float32), wt.reshape(n, n)


def _smooth_res(ru, rv, wt, sg):
    wmax = float(np.max(wt))
    if wmax <= 1e-12:
        z = np.zeros_like(ru)
        return z, z
    w = wt / wmax
    den = nd.gaussian_filter(w, sg, mode='constant', cval=0.0, truncate=3.5)
    nu = nd.gaussian_filter(w * ru, sg, mode='constant', cval=0.0, truncate=3.5)
    nv = nd.gaussian_filter(w * rv, sg, mode='constant', cval=0.0, truncate=3.5)
    ok = den > 2e-4
    du = np.where(ok, nu / np.where(ok, den, 1.0), 0.0)
    dv = np.where(ok, nv / np.where(ok, den, 1.0), 0.0)
    return du.astype(np.float32), dv.astype(np.float32)


def estimate(A, B, G):
    DA = _prep(A, G)
    DB = _prep(B, G)
    vals = np.concatenate([DA.ravel(), DB.ravel()])
    med = float(np.median(vals))
    sig = 1.4826 * float(np.median(np.abs(vals - med)))
    sig = max(sig, 1e-6)
    sig2 = sig * sig

    PA = np.maximum(DA, 0.0).astype(np.float32)
    PB = np.maximum(DB, 0.0).astype(np.float32)
    if float(PA.sum() + PB.sum()) <= 1e-12:
        return 0.0, 0.0

    n = 128
    Y, X = np.mgrid[:n, :n].astype(np.float32)
    U = np.zeros((n, n), dtype=np.float32)
    V = np.zeros((n, n), dtype=np.float32)

    # (window, search step, maximum integer search shift, residual smoothing, interp order)
    stages = (
        (37, 2, 10, 6.0, 1),
        (25, 1, 4, 3.2, 1),
        (17, 1, 3, 2.0, 3),
        (13, 1, 2, 1.1, 3),
    )

    raw_u = raw_v = None
    raw_wt = None

    for si, (W, step, rmax, sg, order) in enumerate(stages):
        shifts = list(range(-rmax, rmax + 1, step))
        yA = Y - 0.5 * V
        xA = X - 0.5 * U
        yB = Y + 0.5 * V
        xB = X + 0.5 * U
        Aw = nd.map_coordinates(PA, [yA, xA], order=order, mode='constant',
                                cval=0.0, prefilter=(order > 1)).astype(np.float32)
        Bw = nd.map_coordinates(PB, [yB, xB], order=order, mode='constant',
                                cval=0.0, prefilter=(order > 1)).astype(np.float32)

        ru, rv, wt = _measure(Aw, Bw, W, shifts, sig2)
        if si == len(stages) - 1:
            raw_u = U + ru
            raw_v = V + rv
            raw_wt = wt

        du, dv = _smooth_res(ru, rv, wt, sg)
        lim = float(rmax + 1.5)
        du = np.clip(du, -lim, lim)
        dv = np.clip(dv, -lim, lim)
        U = np.clip(U + du, -12.0, 12.0).astype(np.float32)
        V = np.clip(V + dv, -12.0, 12.0).astype(np.float32)

    sl = slice(59, 69)
    us = float(np.mean(U[sl, sl]))
    vs = float(np.mean(V[sl, sl]))

    uf, vf = us, vs
    if raw_u is not None:
        w = np.sqrt(np.maximum(raw_wt[sl, sl], 0.0)).ravel()
        ws = float(w.sum())
        if ws > 1e-6:
            ur = float(np.sum(w * raw_u[sl, sl].ravel()) / ws)
            vr = float(np.sum(w * raw_v[sl, sl].ravel()) / ws)
            eff = ws * ws / (float(np.sum(w * w)) + 1e-12)
            alpha = 0.35 * min(1.0, eff / 12.0)
            if np.hypot(ur - us, vr - vs) > 2.0:
                alpha = 0.0
            uf = (1.0 - alpha) * us + alpha * ur
            vf = (1.0 - alpha) * vs + alpha * vr

    if not (np.isfinite(uf) and np.isfinite(vf)):
        return 0.0, 0.0
    return float(np.clip(uf, -12.0, 12.0)), float(np.clip(vf, -12.0, 12.0))
