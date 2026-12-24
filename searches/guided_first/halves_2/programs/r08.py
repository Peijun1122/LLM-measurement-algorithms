import numpy as np
from scipy import ndimage as ndi
from scipy import signal
from numpy.lib.stride_tricks import sliding_window_view

_XY = [(x, y) for y in (-1.0, 0.0, 1.0) for x in (-1.0, 0.0, 1.0)]
_M9 = np.array([[1.0, x, y, x * x, x * y, y * y] for x, y in _XY], float)
_PINV9 = np.linalg.pinv(_M9)


def _peak2d(C):
    rows, cols = C.shape
    j, i = np.unravel_index(np.argmax(C), C.shape)
    pk = float(C[j, i])
    edge = (j == 0 or j == rows - 1 or i == 0 or i == cols - 1)
    ox = oy = 0.0
    ok = False
    if 0 < j < rows - 1 and 0 < i < cols - 1:
        D = C[j - 1:j + 2, i - 1:i + 2].astype(float)
        base = float(D.min())
        V = np.log(np.maximum(D - base + 0.03, 1e-5)).ravel()
        coef = _PINV9 @ V
        hxx, hxy, hyy = 2.0 * coef[3], coef[4], 2.0 * coef[5]
        det = hxx * hyy - hxy * hxy
        if hxx < -1e-8 and det > 1e-10:
            try:
                off = -np.linalg.solve(
                    np.array([[hxx, hxy], [hxy, hyy]], float),
                    np.array([coef[1], coef[2]], float))
                if abs(off[0]) <= 0.95 and abs(off[1]) <= 0.95:
                    ox, oy = float(off[0]), float(off[1])
                    ok = True
            except np.linalg.LinAlgError:
                ok = False
        if not ok:
            den = C[j, i - 1] - 2.0 * C[j, i] + C[j, i + 1]
            if den < -1e-10:
                ox = float(np.clip(0.5 * (C[j, i - 1] - C[j, i + 1]) / den, -0.7, 0.7))
            den = C[j - 1, i] - 2.0 * C[j, i] + C[j + 1, i]
            if den < -1e-10:
                oy = float(np.clip(0.5 * (C[j - 1, i] - C[j + 1, i]) / den, -0.7, 0.7))
    return oy, ox, pk, edge


def _prep(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    R -= np.median(R)
    M = (ndi.gaussian_filter(R, 0.85, mode='nearest')
         - ndi.gaussian_filter(R, 2.6, mode='nearest'))
    q25, q50 = np.percentile(M, [25.0, 50.0])
    sig = (q50 - q25) / 0.67448975
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = 1.4826 * float(np.median(np.abs(M - q50)))
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = float(np.std(M)) + 1e-8
    M = M / sig
    P = np.minimum(np.maximum(M - 0.16, 0.0), 7.5)
    return M, P


def _local_shift(P, Q, cy, cx, w=24, R=8, sigma=None):
    h = w // 2
    if sigma is None:
        sigma = 0.32 * w
    y0 = cy - h - R
    x0 = cx - h - R
    y1 = cy + h + R
    x1 = cx + h + R
    if y0 < 0 or x0 < 0 or y1 > 128 or x1 > 128:
        return 0.0, 0.0, 0.0, True
    A = P[cy - h:cy + h, cx - h:cx + h]
    Breg = Q[y0:y1, x0:x1]
    g = np.exp(-0.5 * ((np.arange(w, dtype=float) - (w - 1) / 2.0) / sigma) ** 2)
    W = g[:, None] * g[None, :]
    SW = float(W.sum())
    am = float((W * A).sum() / SW)
    Ac = A - am
    varA = float((W * Ac * Ac).sum())
    if varA < 1e-9:
        return 0.0, 0.0, 0.0, True
    Vw = sliding_window_view(Breg, (w, w))
    bm = np.sum(Vw * W, axis=(-2, -1)) / SW
    b2 = np.sum(Vw * Vw * W, axis=(-2, -1)) / SW
    varB = np.maximum(b2 - bm * bm, 0.0)
    num = np.sum(Vw * (W * Ac), axis=(-2, -1))
    den = np.sqrt(np.maximum(varA * varB, 1e-14))
    C = np.where(varB > 1e-8, num / den, 0.0)
    oy, ox, pk, edge = _peak2d(C)
    j, i = np.unravel_index(np.argmax(C), C.shape)
    dx = (i - R) + ox
    dy = (j - R) + oy
    return float(np.clip(dx, -8.2, 8.2)), float(np.clip(dy, -8.2, 8.2)), float(pk), bool(edge)


def _basis_mat(dx, dy, deg):
    if deg == 0:
        return np.ones((len(dx), 1), float)
    if deg == 1:
        return np.column_stack([np.ones(len(dx)), dx, dy])
    return np.column_stack([np.ones(len(dx)), dx, dy,
                            dx * dx, dx * dy, dy * dy])


def _rescale_coeff(p, s_old, s_new, deg):
    if deg == 0:
        return p.copy()
    r = s_new / max(s_old, 1e-9)
    q = np.zeros_like(p)
    q[0] = p[0]
    if deg >= 1:
        q[1] = p[1] * r
        q[2] = p[2] * r
    if deg >= 2 and len(p) >= 6:
        q[3] = p[3] * r * r
        q[4] = p[4] * r * r
        q[5] = p[5] * r * r
    return q


def _reg_stage(P, Q, Qsp, Qy, Qx, s, deg, pU, pV, gain, iters=6):
    nb = 1 if deg == 0 else (3 if deg == 1 else 6)
    pU = np.array(pU[:nb], float)
    pV = np.array(pV[:nb], float)
    if len(pU) < nb:
        pU = np.pad(pU, (0, nb - len(pU)))
    if len(pV) < nb:
        pV = np.pad(pV, (0, nb - len(pV)))

    Rw = int(np.ceil(3.0 * s)) + 2
    y0 = max(2, 64 - Rw)
    y1 = min(126, 64 + Rw)
    x0 = max(2, 64 - Rw)
    x1 = min(126, 64 + Rw)

    yy, xx = np.mgrid[y0:y1, x0:x1]
    yyf = yy.astype(float).ravel()
    xxf = xx.astype(float).ravel()
    dx = (xx.astype(float) - 63.5) / s
    dy = (yy.astype(float) - 63.5) / s
    Wsp = np.exp(-0.5 * (dx * dx + dy * dy))
    Wspf = Wsp.ravel()

    B = _basis_mat(dx.ravel(), dy.ravel(), deg)
    Pf = P[y0:y1, x0:x1].ravel()
    N = len(Pf)
    npar = 2 * nb + 1
    pen = np.zeros(npar, float)
    if deg >= 1:
        pen[1] = 0.0008
        pen[2] = 0.0008
        pen[nb + 1] = 0.0008
        pen[nb + 2] = 0.0008
    if deg >= 2:
        pen[3] = 0.006
        pen[4] = 0.006
        pen[5] = 0.006
        pen[nb + 3] = 0.006
        pen[nb + 4] = 0.006
        pen[nb + 5] = 0.006

    last_loss = 1e9
    for it in range(iters):
        U = B @ pU
        V = B @ pV
        qy = yyf + V
        qx = xxf + U
        inside = ((qy >= 0.5) & (qy <= 126.5) & (qx >= 0.5) & (qx <= 126.5))
        Qw = ndi.map_coordinates(Qsp, [qy, qx], order=3, prefilter=False, mode='nearest')
        gy = ndi.map_coordinates(Qy, [qy, qx], order=1, mode='nearest')
        gx = ndi.map_coordinates(Qx, [qy, qx], order=1, mode='nearest')
        res = gain * Qw - Pf
        sc = 1.15
        rho = np.sqrt(1.0 + (res / sc) ** 2)
        wrob = 1.0 / (rho * rho)
        w = Wspf * wrob * inside.astype(float)
        sw = float(w.sum())
        if sw < 1e-10:
            break
        last_loss = float((Wspf * inside * (2.0 * sc * sc * (rho - 1.0))).sum() /
                          max(float((Wspf * inside).sum()), 1e-12))

        J = np.empty((N, npar), float)
        for k in range(nb):
            J[:, k] = gain * gx * B[:, k]
            J[:, nb + k] = gain * gy * B[:, k]
        J[:, -1] = Qw

        H = J.T @ (J * w[:, None])
        rhs = J.T @ (w * res)
        tr = float(np.trace(H))
        H += np.eye(npar) * (1e-5 * tr / npar + 1e-9)
        H += np.diag(pen * sw)
        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
        if not np.all(np.isfinite(dp)):
            break

        dp[:nb] = np.clip(dp[:nb], -1.6, 1.6)
        dp[nb:2 * nb] = np.clip(dp[nb:2 * nb], -1.6, 1.6)
        dp[-1] = float(np.clip(dp[-1], -0.6, 0.6))
        pU += dp[:nb]
        pV += dp[nb:2 * nb]
        gain = float(np.clip(gain + dp[-1], 0.25, 4.5))
        if abs(dp[0]) + abs(dp[nb]) < 0.002 and abs(dp[-1]) < 0.01:
            break

    return pU, pV, gain, last_loss


def _fallback(P, Q):
    u, v, pk, edge = _local_shift(P, Q, 64, 64, w=36, R=8, sigma=12.0)
    if pk < 0.04 or edge:
        u2, v2, pk2, _ = _local_shift(P, Q, 64, 64, w=48, R=8, sigma=15.0)
        if pk2 > pk:
            u, v = u2, v2
    if not np.isfinite(u) or not np.isfinite(v):
        return 0.0, 0.0
    return float(np.clip(u, -8.5, 8.5)), float(np.clip(v, -8.5, 8.5))


def estimate(A, B, G):
    MA, P = _prep(A, G)
    MB, Q = _prep(B, G)

    # Density estimate from local maxima of the matched-filter response.
    mx = ndi.maximum_filter(MA, size=3, mode='nearest')
    mask = (MA >= mx) & (MA > 1.30)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False
    npart = int(np.count_nonzero(mask))
    if npart < 25:
        mask = (MA >= mx) & (MA > 0.95)
        mask[:4, :] = False
        mask[-4:, :] = False
        mask[:, :4] = False
        mask[:, -4:] = False
        npart = int(np.count_nonzero(mask))
    dens = max(float(npart), 12.0) / (128.0 * 128.0)

    # Quadratic window contains about 45 particle images; sparse data use wider.
    s_quad = float(np.clip(np.sqrt(45.0 / (2.0 * np.pi * dens)), 8.0, 25.0))
    s_seed = float(np.clip(0.55 * s_quad, 7.0, 11.5))
    s_mid = float(np.clip(0.76 * s_quad, 8.5, 18.0))

    # Coarse 3x3 correlation nodes supply several possible local motions.
    nodes = []
    for cy in (35, 64, 93):
        for cx in (35, 64, 93):
            du, dv, pk, edge = _local_shift(P, Q, cy, cx, w=28, R=8, sigma=8.2)
            if np.isfinite(pk) and pk > 0.045:
                nodes.append((float(cx - 0.5), float(cy - 0.5), du, dv, pk))

    cand = []
    if nodes:
        wsum = 0.0
        uavg = 0.0
        vavg = 0.0
        for x, y, du, dv, pk in nodes:
            wt = (pk ** 2) * np.exp(-((x - 63.5) ** 2 + (y - 63.5) ** 2) / (2.0 * 24.0 ** 2))
            wsum += wt
            uavg += wt * du
            vavg += wt * dv
        if wsum > 1e-10:
            cand.append((uavg / wsum, vavg / wsum))

        nodes_sorted = sorted(
            nodes,
            key=lambda z: ((z[0] - 63.5) ** 2 + (z[1] - 63.5) ** 2) /
                          max(z[4] ** 2, 0.005))
        for x, y, du, dv, pk in nodes_sorted:
            ok = True
            for uu, vv in cand:
                if (du - uu) ** 2 + (dv - vv) ** 2 < 0.8 ** 2:
                    ok = False
                    break
            if ok:
                cand.append((du, dv))
            if len(cand) >= 5:
                break
    else:
        u0, v0 = _fallback(P, Q)
        cand.append((u0, v0))

    # A small central window can resolve a shear better than a wide node.
    du18, dv18, pk18, ed18 = _local_shift(P, Q, 64, 64, w=18, R=8, sigma=5.6)
    if pk18 > 0.055 and not ed18:
        ok = True
        for uu, vv in cand:
            if (du18 - uu) ** 2 + (dv18 - vv) ** 2 < 0.7 ** 2:
                ok = False
                break
        if ok:
            cand.insert(0, (du18, dv18))
    if not cand:
        cand.append(_fallback(P, Q))

    # Cubic spline prefilter once for warping; smooth derivatives for Jacobian.
    Qsp = ndi.spline_filter(Q, order=3, mode='nearest')
    Qy = ndi.gaussian_filter(Q, 0.75, order=(1, 0), mode='nearest')
    Qx = ndi.gaussian_filter(Q, 0.75, order=(0, 1), mode='nearest')

    best = None
    for u0, v0 in cand[:5]:
        pU, pV, gain, loss = _reg_stage(
            P, Q, Qsp, Qy, Qx, s_seed, 0,
            np.array([u0], float), np.array([v0], float), 1.0, iters=5)
        if best is None or loss < best[0]:
            best = (loss, pU, pV, gain)
    if best is None:
        return _fallback(P, Q)

    _, pU0, pV0, gain = best
    u_init = float(pU0[0])
    v_init = float(pV0[0])
    if (not np.isfinite(u_init)) or (not np.isfinite(v_init)):
        return _fallback(P, Q)

    # Affine stage over a moderate window.
    pU = np.array([u_init, 0.0, 0.0], float)
    pV = np.array([v_init, 0.0, 0.0], float)
    pU, pV, gain, _ = _reg_stage(
        P, Q, Qsp, Qy, Qx, s_mid, 1, pU, pV, gain, iters=6)

    # Final local quadratic field, or affine only for extremely few particles.
    if npart >= 24:
        deg = 2
        nb = 6
        s_fin = s_quad
    else:
        deg = 1
        nb = 3
        s_fin = s_mid

    pU2 = np.zeros(nb, float)
    pV2 = np.zeros(nb, float)
    pU2[:3] = _rescale_coeff(pU, s_mid, s_fin, 1)
    pV2[:3] = _rescale_coeff(pV, s_mid, s_fin, 1)
    pU2, pV2, gain, loss = _reg_stage(
        P, Q, Qsp, Qy, Qx, s_fin, deg, pU2, pV2, gain, iters=7)

    u = float(pU2[0])
    v = float(pV2[0])
    if deg == 2 and len(pU2) >= 6:
        cm = 8.25 / (s_fin * s_fin)
        u += float((pU2[3] + pU2[5]) * cm)
        v += float((pV2[3] + pV2[5]) * cm)

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 10.5 or abs(v) > 10.5:
        return _fallback(P, Q)
    if gain < 0.3 or gain > 4.0:
        return _fallback(P, Q)
    return float(np.clip(u, -8.8, 8.8)), float(np.clip(v, -8.8, 8.8))
