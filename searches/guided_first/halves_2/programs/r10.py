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
    M = (ndi.gaussian_filter(R, 0.90, mode='nearest')
         - ndi.gaussian_filter(R, 2.65, mode='nearest'))
    q25, q50 = np.percentile(M, [25.0, 50.0])
    sig = (q50 - q25) / 0.67448975
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = 1.4826 * float(np.median(np.abs(M - q50)))
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = float(np.std(M)) + 1e-8
    M = M / sig
    P = np.minimum(np.maximum(M - 0.11, 0.0), 12.0)
    return M, P


def _zncc_patch(P, Q, cy, cx, w, R, sigma):
    h = w // 2
    y0, x0 = cy - h - R, cx - h - R
    y1, x1 = cy + h + R, cx + h + R
    if y0 < 0 or x0 < 0 or y1 > 128 or x1 > 128:
        return 0.0, 0.0, 0.0, True
    A = P[cy - h:cy + h, cx - h:cx + h]
    B = Q[y0:y1, x0:x1]
    g = np.exp(-0.5 * ((np.arange(w, dtype=float) - (w - 1) / 2.0) / sigma) ** 2)
    W = g[:, None] * g[None, :]
    SW = float(W.sum())
    am = float((W * A).sum() / SW)
    Ac = A - am
    varA = float((W * Ac * Ac).sum())
    if varA < 1e-9:
        return 0.0, 0.0, 0.0, True

    Vw = sliding_window_view(B, (w, w))
    bm = np.sum(Vw * W, axis=(-2, -1)) / SW
    b2 = np.sum(Vw * Vw * W, axis=(-2, -1)) / SW
    varB = np.maximum(b2 - bm * bm, 0.0)
    num = np.sum(Vw * (W * Ac), axis=(-2, -1))
    den = np.sqrt(np.maximum(varA * varB, 1e-14))
    C = np.where(varB > 1e-8, num / den, 0.0)
    oy, ox, pk, edge = _peak2d(C)
    j, i = np.unravel_index(np.argmax(C), C.shape)
    return (float(np.clip((i - R) + ox, -8.4, 8.4)),
            float(np.clip((j - R) + oy, -8.4, 8.4)),
            float(pk), bool(edge))


def _fallback(P, Q):
    for w, sig in ((28, 8.5), (40, 12.0), (52, 15.0)):
        u, v, pk, edge = _zncc_patch(P, Q, 64, 64, w, 8, sig)
        if pk > 0.035 and not edge:
            return float(u), float(v)
    return 0.0, 0.0


def _coarse(P, Q, dense):
    w = 24 if dense else 32
    R = 8
    h = w // 2
    hR = h + R
    ic = np.array([24, 44, 64, 84, 104], int)
    centers = ic.astype(float) - 0.5
    g = np.arange(w, dtype=float) - (w - 1) / 2.0
    w1 = np.exp(-0.5 * (g / (0.27 * w)) ** 2)
    W = w1[:, None] * w1[None, :]
    SW = float(W.sum())

    eb = ndi.gaussian_filter(Q * Q, max(4.5, 0.31 * w), mode='constant')
    dg = np.arange(-R, R + 1, dtype=float)
    U = np.zeros((5, 5), float)
    V = np.zeros((5, 5), float)
    wt = np.zeros((5, 5), float)
    valid = np.zeros((5, 5), bool)

    for jj, cy in enumerate(ic):
        for ii, cx in enumerate(ic):
            A = P[cy - h:cy + h, cx - h:cx + h]
            Breg = Q[cy - hR:cy + hR, cx - hR:cx + hR]
            ma = float((W * A).sum() / SW)
            Ac = (A - ma) * W
            varA = float((W * (A - ma) ** 2).sum())
            if varA < 1e-10:
                continue
            num = signal.fftconvolve(Breg, Ac[::-1, ::-1], mode='valid')
            yy = (cy - 0.5) + dg[:, None] + np.zeros((1, 2 * R + 1))
            xx = (cx - 0.5) + dg[None, :] + np.zeros((2 * R + 1, 1))
            ebs = ndi.map_coordinates(eb, [yy, xx], order=1, mode='nearest')
            C = num / np.sqrt(np.maximum(ebs, 1e-12))
            oy, ox, pk, edge = _peak2d(C)
            j, i = np.unravel_index(np.argmax(C), C.shape)
            conf = pk / np.sqrt(max(varA * SW, 1e-12))
            if (not np.isfinite(conf)) or conf < 0.050:
                continue
            U[jj, ii] = np.clip((i - R) + ox, -8.5, 8.5)
            V[jj, ii] = np.clip((j - R) + oy, -8.5, 8.5)
            wt[jj, ii] = max(conf, 0.0) ** 2
            valid[jj, ii] = True

    sw = float(wt.sum())
    if sw > 1e-12:
        fu = float((U * wt).sum() / sw)
        fv = float((V * wt).sum() / sw)
    else:
        fu = fv = 0.0
    if valid.sum() < 3:
        fu = fv = 0.0
    U[~valid] = fu
    V[~valid] = fv

    Y, X = np.mgrid[:128, :128].astype(float)
    gy = (Y - centers[0]) / 20.0
    gx = (X - centers[0]) / 20.0
    du = ndi.map_coordinates(U, [gy, gx], order=1, mode='nearest')
    dv = ndi.map_coordinates(V, [gy, gx], order=1, mode='nearest')
    return du, dv


def _grid_matrices(n):
    knots = np.linspace(0.0, 127.0, n)
    step = knots[1] - knots[0]
    B1 = np.zeros((128, n), float)
    x = np.arange(128, dtype=float)
    pos = x / step
    ii = np.floor(pos).astype(int)
    ii = np.clip(ii, 0, n - 2)
    ff = np.clip(pos - ii, 0.0, 1.0)
    ar = np.arange(128)
    B1[ar, ii] = 1.0 - ff
    B1[ar, ii + 1] = ff

    Bfull = np.einsum('yi,xj->yxij', B1, B1).reshape(128 * 128, n * n)

    rows = []
    for i in range(n):
        for j in range(n - 2):
            r = np.zeros(n * n, float)
            r[i * n + j] = 1.0
            r[i * n + j + 1] = -2.0
            r[i * n + j + 2] = 1.0
            rows.append(r)
    for i in range(n - 2):
        for j in range(n):
            r = np.zeros(n * n, float)
            r[i * n + j] = 1.0
            r[(i + 1) * n + j] = -2.0
            r[(i + 2) * n + j] = 1.0
            rows.append(r)
    D = np.asarray(rows, float)
    DtD = D.T @ D
    return B1, Bfull, DtD


def _run_stage(Ps, Qs, ug, vg, gain, Bfull, DtD, n, Xf, Yf,
               iters, crob, step, alpha):
    m = n * n
    Qsp = ndi.spline_filter(Qs, order=3, mode='nearest')
    Qx = ndi.gaussian_filter(Qs, 0.72, order=(0, 1), mode='nearest')
    Qy = ndi.gaussian_filter(Qs, 0.72, order=(1, 0), mode='nearest')
    trD = float(np.trace(DtD)) + 1e-9

    for _ in range(iters):
        u_img = (Bfull @ ug).reshape(128, 128)
        v_img = (Bfull @ vg).reshape(128, 128)
        qx = Xf + u_img
        qy = Yf + v_img
        inside = (qx >= 0.0) & (qx <= 127.0) & (qy >= 0.0) & (qy <= 127.0)
        qxf = qx.ravel()
        qyf = qy.ravel()

        Qw = ndi.map_coordinates(Qsp, [qyf, qxf], order=3,
                                 prefilter=False, mode='nearest').reshape(128, 128)
        gx = ndi.map_coordinates(Qx, [qyf, qxf], order=1,
                                 mode='nearest').reshape(128, 128)
        gy = ndi.map_coordinates(Qy, [qyf, qxf], order=1,
                                 mode='nearest').reshape(128, 128)

        r = gain * Qw - Ps
        active = inside & ((Ps > 0.025) | (gain * Qw > 0.045))
        idx = np.flatnonzero(active.ravel())
        if len(idx) < 80:
            active = inside & ((Ps > 0.002) | (gain * Qw > 0.004))
            idx = np.flatnonzero(active.ravel())
        if len(idx) < 50:
            break
        if len(idx) > 2600:
            take = np.linspace(0, len(idx) - 1, 2600).astype(int)
            idx = idx[take]

        rr = r.ravel()[idx]
        w = 1.0 / (1.0 + (rr / crob) ** 2)
        Bs = Bfull[idx]
        gxf = gx.ravel()[idx]
        gyf = gy.ravel()[idx]
        qwf = Qw.ravel()[idx]

        J = np.empty((len(idx), 2 * m + 1), float)
        J[:, :m] = (gain * gxf)[:, None] * Bs
        J[:, m:2 * m] = (gain * gyf)[:, None] * Bs
        J[:, -1] = qwf

        H = (J * w[:, None]).T @ J
        rhs = J.T @ (w * rr)

        tu = float(np.trace(H[:m, :m]))
        tv = float(np.trace(H[m:2 * m, m:2 * m]))
        lam = alpha * (tu + tv) / (2.0 * trD)
        lam = max(lam, 1e-5)
        H[:m, :m] += lam * DtD
        H[m:2 * m, m:2 * m] += lam * DtD
        rhs[:m] += lam * (DtD @ ug)
        rhs[m:2 * m] += lam * (DtD @ vg)

        tr = float(np.trace(H))
        H += np.eye(2 * m + 1) * (1e-5 * tr / (2 * m + 1) + 1e-9)
        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
        if not np.all(np.isfinite(dp)):
            break

        dp[:m] = np.clip(dp[:m], -step, step)
        dp[m:2 * m] = np.clip(dp[m:2 * m], -step, step)
        dp[-1] = float(np.clip(dp[-1], -0.45, 0.45))

        ug = np.clip(ug + dp[:m], -9.0, 9.0)
        vg = np.clip(vg + dp[m:2 * m], -9.0, 9.0)
        gain = float(np.clip(gain + dp[-1], 0.22, 4.5))

        if (np.max(np.abs(dp[:m])) + np.max(np.abs(dp[m:2 * m])) < 0.004
                and abs(dp[-1]) < 0.004):
            break

    return ug, vg, gain


def estimate(A, B, G):
    MA, P = _prep(A, G)
    MB, Q = _prep(B, G)

    if P.sum() < 1e-7 or Q.sum() < 1e-7:
        return _fallback(P, Q)

    mx = ndi.maximum_filter(MA, size=3, mode='nearest')
    cnt_mask = (MA >= mx) & (MA > 1.22)
    cnt_mask[:4, :] = False
    cnt_mask[-4:, :] = False
    cnt_mask[:, :4] = False
    cnt_mask[:, -4:] = False
    ncount = int(np.count_nonzero(cnt_mask))
    dense = ncount > 360

    U0, V0 = _coarse(P, Q, dense)

    n = 6
    B1, Bfull, DtD = _grid_matrices(n)
    knots = np.linspace(0.0, 127.0, n)
    KY, KX = np.meshgrid(knots, knots, indexing='ij')
    ug = ndi.map_coordinates(U0, [KY, KX], order=1, mode='nearest').ravel()
    vg = ndi.map_coordinates(V0, [KY, KX], order=1, mode='nearest').ravel()

    gain0 = float(np.sum(P) / max(np.sum(Q), 1e-9))
    gain = float(np.clip(gain0, 0.45, 2.4))

    Yf, Xf = np.mgrid[:128, :128].astype(float)

    Pb = ndi.gaussian_filter(P, 0.85, mode='nearest')
    Qb = ndi.gaussian_filter(Q, 0.85, mode='nearest')
    ug, vg, gain = _run_stage(
        Pb, Qb, ug, vg, gain, Bfull, DtD, n, Xf, Yf,
        iters=3, crob=1.55, step=0.95, alpha=0.035)

    ug, vg, gain = _run_stage(
        P, Q, ug, vg, gain, Bfull, DtD, n, Xf, Yf,
        iters=5, crob=1.10, step=0.60, alpha=0.022)

    u_img = (Bfull @ ug).reshape(128, 128)
    v_img = (Bfull @ vg).reshape(128, 128)
    u = float(np.mean(u_img[59:69, 59:69]))
    v = float(np.mean(v_img[59:69, 59:69]))

    if ((not np.isfinite(u)) or (not np.isfinite(v))
            or abs(u) > 9.3 or abs(v) > 9.3
            or gain < 0.25 or gain > 4.4):
        u, v = _fallback(P, Q)
    return float(np.clip(u, -8.9, 8.9)), float(np.clip(v, -8.9, 8.9))
