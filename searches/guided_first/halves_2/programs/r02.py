import numpy as np
from scipy import ndimage as ndi
from scipy import signal


def _peak2d(C):
    j, i = np.unravel_index(np.argmax(C), C.shape)
    n = C.shape[0]
    pk = float(C[j, i])
    base = float(C.min())
    D = C - base + 1e-9

    def para(a, b, c):
        la, lb, lc = np.log(max(a, 1e-12)), np.log(max(b, 1e-12)), np.log(max(c, 1e-12))
        den = 2.0 * lb - la - lc
        if den >= -1e-10:
            return 0.0
        return float(np.clip(0.5 * (lc - la) / den, -0.75, 0.75))

    if 1 <= j < n - 1 and 1 <= i < n - 1:
        V = np.log(np.maximum(D[j - 1:j + 2, i - 1:i + 2], 1e-12))
        xs, ys, vals = [], [], []
        for ry, dy in enumerate((-1, 0, 1)):
            for rx, dx in enumerate((-1, 0, 1)):
                xs.append(dx); ys.append(dy); vals.append(V[ry, rx])
        M = np.array([[1.0, x, y, x * x, x * y, y * y]
                      for x, y in zip(xs, ys)], float)
        coef = np.linalg.lstsq(M, np.array(vals, float), rcond=None)[0]
        H = np.array([[2.0 * coef[3], coef[4]],
                      [coef[4], 2.0 * coef[5]]], float)
        g = np.array([coef[1], coef[2]], float)
        det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
        ok = False
        if H[0, 0] < -1e-8 and det > 1e-8:
            off = -np.linalg.solve(H, g)
            if abs(off[0]) <= 1.1 and abs(off[1]) <= 1.1:
                dx, dy = float(off[0]), float(off[1])
                ok = True
        if not ok:
            dx = para(D[j, i - 1], D[j, i], D[j, i + 1])
            dy = para(D[j - 1, i], D[j, i], D[j + 1, i])
        return j + dy, i + dx, pk
    return float(j), float(i), pk


def _corr_at(Pp, Qp, g1, g2, cy, cx, w, W, SW, R, pad=16):
    sy = int(round(cy - (w - 1) / 2.0))
    sx = int(round(cx - (w - 1) / 2.0))
    A = Pp[sy + pad:sy + pad + w, sx + pad:sx + pad + w]
    Amean = float((W * A).sum() / SW)
    Ac = A - Amean
    Ap = W * Ac
    normA = float((W * Ac * Ac).sum())

    L = w + 2 * R
    B = Qp[sy - R + pad:sy - R + pad + L, sx - R + pad:sx - R + pad + L]
    if normA <= 1e-14:
        return 0.0, 0.0, 0.0, 0.0
    num = signal.fftconvolve(B, Ap[::-1, ::-1], mode='valid')

    dg = np.arange(-R, R + 1, dtype=float)
    yy, xx = np.meshgrid(cy + dg, cx + dg, indexing='ij')
    s1 = ndi.map_coordinates(g1, [yy, xx], order=1, mode='nearest')
    s2 = ndi.map_coordinates(g2, [yy, xx], order=1, mode='nearest')
    varB = np.maximum(s2 - s1 * s1, 0.0)
    den = np.sqrt(np.maximum(normA, 1e-14) * np.maximum(SW * varB, 1e-14))
    C = num / den
    ys, xs, pk = _peak2d(C)
    return float(ys - R), float(xs - R), pk, normA


def _smooth_grid(V, Wt, sigma, fallback):
    if Wt.sum() <= 1e-16:
        return np.full_like(V, fallback)
    num = ndi.gaussian_filter(V * Wt, sigma, mode='nearest', truncate=2.0)
    den = ndi.gaussian_filter(Wt, sigma, mode='nearest', truncate=2.0)
    out = np.where(den > 1e-14, num / np.maximum(den, 1e-14), fallback)
    return out


def _dense_from_grid(U, step=20.0, x0=23.5):
    Y, X = np.mgrid[:128, :128].astype(float)
    gy = (Y - x0) / step
    gx = (X - x0) / step
    return ndi.map_coordinates(U, [gy, gx], order=3, mode='nearest')


def _pass(P, Q, w, R, centers, prev=None, prev_fallback=0.0):
    sigma = w / 4.0
    g1 = ndi.gaussian_filter(Q, sigma, mode='constant', truncate=2.0)
    g2 = ndi.gaussian_filter(Q * Q, sigma, mode='constant', truncate=2.0)
    pad = 16
    Pp = np.pad(P, pad)
    Qp = np.pad(Q, pad)

    wy = np.exp(-0.5 * ((np.arange(w) - (w - 1) / 2.0) / sigma) ** 2)
    W = wy[:, None] * wy[None, :]
    SW = float(W.sum())

    ng = len(centers)
    du = np.zeros((ng, ng), float)
    dv = np.zeros((ng, ng), float)
    wt = np.zeros((ng, ng), float)

    for j, cy in enumerate(centers):
        for i, cx in enumerate(centers):
            dy, dx, pk, na = _corr_at(Pp, Qp, g1, g2, cy, cx, w, W, SW, R, pad)
            du[j, i] = dx
            dv[j, i] = dy
            wt[j, i] = max(na, 0.0) * max(pk, 0.0) ** 2

    if prev is None:
        if wt.sum() > 1e-16:
            fu = float((wt * du).sum() / wt.sum())
            fv = float((wt * dv).sum() / wt.sum())
        else:
            fu, fv = 0.0, 0.0
        U = _smooth_grid(du, wt, 0.65, fu)
        V = _smooth_grid(dv, wt, 0.65, fv)
    else:
        Ugg, Vgg = prev
        su = _smooth_grid(du, wt, 0.65, 0.0)
        sv = _smooth_grid(dv, wt, 0.65, 0.0)
        U = Ugg + su
        V = Vgg + sv
    return U, V


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    P = A - G
    Q = B - G
    medP = float(np.median(P))
    medQ = float(np.median(Q))
    P -= medP
    Q -= medQ

    q25P = float(np.percentile(P, 25))
    q25Q = float(np.percentile(Q, 25))
    sig = -0.5 * (q25P + q25Q) / 0.67448975
    if not np.isfinite(sig) or sig <= 1e-8:
        ab = np.concatenate([P.ravel(), Q.ravel()])
        sig = 1.4826 * float(np.median(np.abs(ab - np.median(ab))))
    if not np.isfinite(sig) or sig <= 1e-8:
        sig = float(np.std(P) + np.std(Q) + 1e-6)
    thr = 0.25 * sig
    P = np.maximum(P - thr, 0.0)
    Q = np.maximum(Q - thr, 0.0)

    centers = np.array([23.5, 43.5, 63.5, 83.5, 103.5], float)
    Y, X = np.mgrid[:128, :128].astype(float)

    # Coarse local fields, then two deformation residual passes.
    Ug, Vg = _pass(P, Q, 44, 10, centers, None)
    u = _dense_from_grid(Ug)
    v = _dense_from_grid(Vg)
    Qw = ndi.map_coordinates(Q, [Y + v, X + u], order=3, mode='nearest')
    Ug, Vg = _pass(P, Qw, 38, 5, centers, (Ug, Vg))
    u = _dense_from_grid(Ug)
    v = _dense_from_grid(Vg)

    Qw = ndi.map_coordinates(Q, [Y + v, X + u], order=3, mode='nearest')
    Ug, Vg = _pass(P, Qw, 32, 3, centers, (Ug, Vg))
    u = _dense_from_grid(Ug)
    v = _dense_from_grid(Vg)

    # Large centre-weighted residual correlation after deformation.
    Qw = ndi.map_coordinates(Q, [Y + v, X + u], order=3, mode='nearest')
    wfin, Rfin = 64, 5
    sigma = wfin / 4.0
    g1 = ndi.gaussian_filter(Qw, sigma, mode='constant', truncate=2.0)
    g2 = ndi.gaussian_filter(Qw * Qw, sigma, mode='constant', truncate=2.0)
    pad = 16
    Pp = np.pad(P, pad)
    Qp = np.pad(Qw, pad)
    wy = np.exp(-0.5 * ((np.arange(wfin) - (wfin - 1) / 2.0) / sigma) ** 2)
    W = wy[:, None] * wy[None, :]
    SW = float(W.sum())
    rdy, rdx, pk, na = _corr_at(Pp, Qp, g1, g2, 63.5, 63.5,
                                wfin, W, SW, Rfin, pad)

    uc = float(np.mean(u[59:69, 59:69]))
    vc = float(np.mean(v[59:69, 59:69]))
    if np.isfinite(rdx) and np.isfinite(rdy) and na > 1e-12:
        uc += rdx
        vc += rdy
    return uc, vc
