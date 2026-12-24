import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

_A9 = np.array([[1.0, x, y, x*x, x*y, y*y]
                for y in (-1, 0, 1) for x in (-1, 0, 1)], float)
_PINV9 = np.linalg.pinv(_A9)


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.65, 0.65))


def _sub2d(C, j, i, base):
    S0, S1 = C.shape
    if j < 1 or j >= S0 - 1 or i < 1 or i >= S1 - 1:
        return 0.0, 0.0
    V = C[j - 1:j + 2, i - 1:i + 2] - base
    pk = float(V[1, 1])
    if not np.isfinite(pk) or pk <= 1e-12:
        return 0.0, 0.0
    if np.all(V > 0.035 * pk):
        L = np.log(V)
        cf = _PINV9 @ L.ravel()
        bx, by = float(cf[1]), float(cf[2])
        dxx, exy, fyy = float(cf[3]), float(cf[4]), float(cf[5])
        det = 4.0 * dxx * fyy - exy * exy
        if dxx < -1e-9 and fyy < -1e-9 and det > 1e-11:
            sx = (-2.0 * fyy * bx + exy * by) / det
            sy = (exy * bx - 2.0 * dxx * by) / det
            if np.isfinite(sx) and np.isfinite(sy):
                return float(np.clip(sx, -0.7, 0.7)), float(np.clip(sy, -0.7, 0.7))
    sx = _p3(float(V[1, 0]), pk, float(V[1, 2]))
    sy = _p3(float(V[0, 1]), pk, float(V[2, 1]))
    return sx, sy


def _prep(I, G):
    H = np.asarray(I, float) - np.asarray(G, float)
    return (nd.gaussian_filter(H, 0.75, mode='nearest')
            - nd.gaussian_filter(H, 3.0, mode='nearest'))


def _initial(a, b):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = 63.5
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 30.0 ** 2))
    sw = float(w.sum()) + 1e-30
    aa = (a - float((w * a).sum()) / sw) * w
    bb = (b - float((w * b).sum()) / sw) * w
    if float((aa * aa).sum() + (bb * bb).sum()) <= 1e-16:
        return 0.0, 0.0
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    R = 10
    q = n // 2
    S = C[q - R:q + R + 1, q - R:q + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    dx = _p3(float(S[j, i - 1]), float(S[j, i]), float(S[j, i + 1])) if 0 < i < 2 * R else 0.0
    dy = _p3(float(S[j - 1, i]), float(S[j, i]), float(S[j + 1, i])) if 0 < j < 2 * R else 0.0
    return (float(np.clip(i - R + dx, -10.0, 10.0)),
            float(np.clip(j - R + dy, -10.0, 10.0)))


def _measure(Aw, Bw, sigma, R, sig2, centers):
    n = Aw.shape[0]
    h = int(2.5 * sigma + 0.5)
    W = 2 * h + 1
    L = W + 2 * R
    S = 2 * R + 1
    N2 = float(W * W)

    yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(float)
    w = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    w /= (float(w.sum()) + 1e-30)

    # Normalized Gaussian local means and variances for candidate patches.
    fA = nd.gaussian_filter(Aw, sigma, mode='nearest', truncate=2.5)
    fA2 = nd.gaussian_filter(Aw * Aw, sigma, mode='nearest', truncate=2.5)
    vA = np.maximum(fA2 - fA * fA, 0.0)
    fB = nd.gaussian_filter(Bw, sigma, mode='nearest', truncate=2.5)
    fB2 = nd.gaussian_filter(Bw * Bw, sigma, mode='nearest', truncate=2.5)
    vB = np.maximum(fB2 - fB * fB, 0.0)

    reg = 0.12 * sig2 + 1e-12
    xs, ys, us, vs, ws = [], [], [], [], []

    for cy, cx in centers:
        sy = cy - h - R
        sx = cx - h - R
        if sy < 0 or sx < 0 or sy + L > n or sx + L > n:
            continue

        TA = Aw[cy - h:cy + h + 1, cx - h:cx + h + 1]
        TB = Bw[cy - h:cy + h + 1, cx - h:cx + h + 1]
        if TA.shape != (W, W) or TB.shape != (W, W):
            continue

        ma = float((w * TA).sum())
        devA = TA - ma
        tA = w * devA
        varA = float((tA * devA).sum())
        mb = float((w * TB).sum())
        devB = TB - mb
        tB = w * devB
        varB = float((tB * devB).sum())

        QA = Aw[sy:sy + L, sx:sx + L]
        QB = Bw[sy:sy + L, sx:sx + L]
        swB = sliding_window_view(QB, (W, W))
        swA = sliding_window_view(QA, (W, W))
        numF = np.tensordot(swB, tA, axes=([2, 3], [0, 1]))
        numR = np.tensordot(swA, tB, axes=([2, 3], [0, 1]))

        sB = vB[cy - R:cy + R + 1, cx - R:cx + R + 1]
        sA = vA[cy - R:cy + R + 1, cx - R:cx + R + 1]
        CF = np.clip(numF / (np.sqrt(np.maximum(varA + reg, 1e-18)
                                      * np.maximum(sB + reg, 1e-18)) + 1e-15), -1.0, 1.0)
        CR = np.clip(numR / (np.sqrt(np.maximum(varB + reg, 1e-18)
                                      * np.maximum(sA + reg, 1e-18)) + 1e-15), -1.0, 1.0)
        C = CF + CR[::-1, ::-1]

        floor = float(np.median(C))
        cmax = float(np.max(C))
        if not np.isfinite(cmax) or cmax - floor < 0.10:
            continue

        lm = (C == nd.maximum_filter(C, size=3, mode='constant', cval=-1e9))
        rel_floor = max(0.09, 0.50 * (cmax - floor))
        for j, i in np.argwhere(lm):
            j = int(j)
            i = int(i)
            pk = float(C[j, i])
            prom = pk - floor
            if prom < rel_floor:
                continue

            raw = max(float(numF[j, i]), 0.0) + max(float(numR[S - 1 - j, S - 1 - i]), 0.0)
            if raw <= 0.0:
                continue

            dx_sub, dy_sub = _sub2d(C, j, i, floor)
            ur = float(i - R) + dx_sub
            vr = float(j - R) + dy_sub

            edge = (j == 0 or j == S - 1 or i == 0 or i == S - 1)
            wt = prom * (raw / (sig2 + 1e-12))
            if edge:
                wt *= 0.20
            if not np.isfinite(wt) or wt <= 0.0:
                continue

            xs.append(float(cx))
            ys.append(float(cy))
            us.append(ur)
            vs.append(vr)
            ws.append(wt)

    return (np.asarray(xs, float), np.asarray(ys, float),
            np.asarray(us, float), np.asarray(vs, float),
            np.asarray(ws, float))


def _fit_poly(xp, yp, us, vs, wt, spatial_sigma, win_sigma):
    outu = np.zeros(6, float)
    outv = np.zeros(6, float)
    if len(xp) == 0:
        return outu, outv
    ok = (np.isfinite(xp) & np.isfinite(yp) & np.isfinite(us) &
          np.isfinite(vs) & (wt > 1e-30))
    if not np.any(ok):
        return outu, outv
    xp, yp, us, vs, wt = xp[ok], yp[ok], us[ok], vs[ok], wt[ok]

    X = (xp - 63.5) / 10.0
    Y = (yp - 63.5) / 10.0
    r2 = (xp - 63.5) ** 2 + (yp - 63.5) ** 2
    w = wt * np.exp(-r2 / (2.0 * spatial_sigma * spatial_sigma))
    wmax = float(np.max(w))
    if not np.isfinite(wmax) or wmax <= 1e-30:
        return outu, outv
    w = w / wmax

    delta = (win_sigma * win_sigma) / 100.0
    n = len(X)
    spread = float(np.sum(w * (X * X + Y * Y)) / (np.sum(w) + 1e-30))
    use_quad = (n >= 8 and spread > 0.04)

    if use_quad:
        D = np.column_stack([np.ones(n), X, Y, X * X + delta,
                             X * Y, Y * Y + delta])
        k = 6
    else:
        D = np.column_stack([np.ones(n), X, Y])
        k = 3

    H = D.T @ (D * w[:, None])
    tr = max(float(np.trace(H)), 1e-12)
    H += np.eye(k) * (1e-6 * tr / k + 1e-12)
    rhs = D.T @ (w[:, None] * np.column_stack([us, vs]))
    try:
        cf = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        cf = np.linalg.lstsq(H, rhs, rcond=None)[0]

    if not np.all(np.isfinite(cf)):
        return outu, outv
    outu[:k] = cf[:, 0]
    outv[:k] = cf[:, 1]
    return outu, outv


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    DA = _prep(A, G)
    DB = _prep(B, G)
    vals = np.concatenate([DA.ravel(), DB.ravel()])
    medv = float(np.median(vals))
    sig = 1.4826 * float(np.median(np.abs(vals - medv)))
    sig = max(sig, 1e-6)
    sig2 = sig * sig

    # Mild symmetric soft threshold keeps sign and suppresses pure noise.
    thr = 0.10 * sig
    PA = np.sign(DA) * np.maximum(np.abs(DA) - thr, 0.0)
    PB = np.sign(DB) * np.maximum(np.abs(DB) - thr, 0.0)
    if float((PA * PA).sum() + (PB * PB).sum()) <= 1e-12:
        return 0.0, 0.0

    # Particle-density estimate decides correlation window scale.
    def _count(P):
        mx = nd.maximum_filter(P, size=3, mode='nearest')
        return int(np.sum((P >= mx) & (P > 2.2 * sig)))
    dens = 0.5 * (_count(PA) + _count(PB)) / float(PA.size)
    dens = float(np.clip(dens, 0.005, 0.16))
    sig0 = float(np.clip(np.sqrt(5.0 / (2.0 * np.pi * dens)), 3.0, 7.0))
    sig_coarse = float(np.clip(1.35 * sig0, 4.5, 8.5))
    sig_mid = float(np.clip(sig0, 3.5, 7.0))
    sig_fin = float(np.clip(0.80 * sig0, 2.8, 5.5))

    u0, v0 = _initial(PA, PB)
    if not (np.isfinite(u0) and np.isfinite(v0)):
        u0 = v0 = 0.0

    pu = np.zeros(6, float)
    pv = np.zeros(6, float)
    pu[0] = u0
    pv[0] = v0

    n = 128
    Y, X = np.mgrid[:n, :n].astype(float)
    xn = (X - 63.5) / 10.0
    yn = (Y - 63.5) / 10.0

    off1 = (-22, 0, 22)
    off2 = (-16, -8, 0, 8, 16)
    off3 = (-10, -5, 0, 5, 10)
    centers1 = [(64 + oy, 64 + ox) for oy in off1 for ox in off1]
    centers2 = [(64 + oy, 64 + ox) for oy in off2 for ox in off2]
    centers3 = [(64 + oy, 64 + ox) for oy in off3 for ox in off3]

    stages = (
        (sig_coarse, 9, centers1, 40.0, 1, False),
        (sig_mid,    5, centers2, 28.0, 1, False),
        (sig_fin,    4, centers3, 18.0, 3, True),
    )

    m2 = 8.25 / 100.0
    final_u = pu[0] + (pu[3] + pu[5]) * m2
    final_v = pv[0] + (pv[3] + pv[5]) * m2

    for sigma, R, centers, sp_sig, order, is_final in stages:
        U = pu[0] + pu[1] * xn + pu[2] * yn + pu[3] * xn * xn + pu[4] * xn * yn + pu[5] * yn * yn
        V = pv[0] + pv[1] * xn + pv[2] * yn + pv[3] * xn * xn + pv[4] * xn * yn + pv[5] * yn * yn
        U = np.clip(U, -12.0, 12.0)
        V = np.clip(V, -12.0, 12.0)

        yA = Y - 0.5 * V
        xA = X - 0.5 * U
        yB = Y + 0.5 * V
        xB = X + 0.5 * U

        Aw = nd.map_coordinates(PA, [yA, xA], order=order, mode='constant', cval=0.0)
        Bw = nd.map_coordinates(PB, [yB, xB], order=order, mode='constant', cval=0.0)

        xs, ys, us, vs, wt = _measure(Aw, Bw, sigma, R, sig2, centers)

        if is_final:
            # Fallback: update the global polynomial with this residual.
            cu_g, cv_g = _fit_poly(xs, ys, us, vs, wt, 20.0, sigma)
            puf = pu + cu_g
            pvf = pv + cv_g
            fallback_u = float(puf[0] + (puf[3] + puf[5]) * m2)
            fallback_v = float(pvf[0] + (pvf[3] + pvf[5]) * m2)

            u_cur = float(pu[0] + (pu[3] + pu[5]) * m2)
            v_cur = float(pv[0] + (pv[3] + pv[5]) * m2)

            got_local = False
            if len(xs) >= 3:
                sig_loc = float(np.clip(2.2 * sigma, 8.0, 15.0))
                cu_l, cv_l = _fit_poly(xs, ys, us, vs, wt, sig_loc, sigma)
                du = float(cu_l[0] + (cu_l[3] + cu_l[5]) * m2)
                dv = float(cv_l[0] + (cv_l[3] + cv_l[5]) * m2)
                if np.isfinite(du) and np.isfinite(dv):
                    final_u = u_cur + du
                    final_v = v_cur + dv
                    got_local = True
            if not got_local:
                final_u, final_v = fallback_u, fallback_v
        else:
            cu, cv = _fit_poly(xs, ys, us, vs, wt, sp_sig, sigma)
            pu += cu
            pv += cv

    if not (np.isfinite(final_u) and np.isfinite(final_v)):
        return float(u0), float(v0)
    return float(np.clip(final_u, -12.0, 12.0)), float(np.clip(final_v, -12.0, 12.0))
