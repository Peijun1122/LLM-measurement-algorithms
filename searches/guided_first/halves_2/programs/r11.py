import numpy as np
from scipy import ndimage as ndi
from scipy import signal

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
    M = (ndi.gaussian_filter(R, 0.88, mode='nearest')
         - ndi.gaussian_filter(R, 2.60, mode='nearest'))
    q25, q50 = np.percentile(M, [25.0, 50.0])
    sig = (q50 - q25) / 0.67448975
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = 1.4826 * float(np.median(np.abs(M - q50)))
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = float(np.std(M)) + 1e-8
    M = M / sig
    P = np.minimum(np.maximum(M - 0.15, 0.0), 8.0)
    return M, P


def _probe_scale(P, Q, centers, w, R=9):
    h = w // 2
    sigma = 0.28 * w
    g = np.arange(w, dtype=float) - (w - 1) / 2.0
    w1 = np.exp(-0.5 * (g / sigma) ** 2)
    W = w1[:, None] * w1[None, :]
    SW = float(W.sum())

    bm = ndi.gaussian_filter(Q, sigma, mode='nearest')
    b2 = ndi.gaussian_filter(Q * Q, sigma, mode='nearest')
    dg = np.arange(-R, R + 1, dtype=float)
    DY, DX = np.meshgrid(dg, dg, indexing='ij')

    out = []
    for cy, cx in centers:
        y0a, x0a = cy - h, cx - h
        y1a, x1a = cy + h, cx + h
        y0b, x0b = cy - h - R, cx - h - R
        y1b, x1b = cy + h + R, cx + h + R
        if y0b < 0 or x0b < 0 or y1b > 128 or x1b > 128:
            continue
        A = P[y0a:y1a, x0a:x1a]
        if A.shape != (w, w):
            continue
        ma = float((W * A).sum() / SW)
        Ac0 = A - ma
        vAsum = float((W * Ac0 * Ac0).sum())
        if vAsum < 1e-7:
            continue
        vAw = vAsum / SW
        Ac = Ac0 * W
        Breg = Q[y0b:y1b, x0b:x1b]
        num = signal.fftconvolve(Breg, Ac[::-1, ::-1], mode='valid')
        if num.shape != (2 * R + 1, 2 * R + 1):
            continue

        yy = (cy - 0.5) + DY
        xx = (cx - 0.5) + DX
        bms = ndi.map_coordinates(bm, [yy.ravel(), xx.ravel()],
                                  order=1, mode='nearest').reshape(num.shape)
        b2s = ndi.map_coordinates(b2, [yy.ravel(), xx.ravel()],
                                  order=1, mode='nearest').reshape(num.shape)
        vBw = np.maximum(b2s - bms * bms, 0.0)
        C = num / (SW * np.sqrt(np.maximum(vAw * vBw, 1e-12)) + 1e-12)

        oy, ox, pk, edge = _peak2d(C)
        if edge or not np.isfinite(pk) or pk < 0.045:
            continue
        j, i = np.unravel_index(np.argmax(C), C.shape)
        dx = float(np.clip((i - R) + ox, -8.8, 8.8))
        dy = float(np.clip((j - R) + oy, -8.8, 8.8))
        info = float(np.clip(vAsum, 0.0, 3200.0)) * max(float(pk), 0.0) ** 2
        if info > 1e-8:
            out.append((float(cy - 0.5), float(cx - 0.5), dx, dy, info, float(pk)))
    return out


def _basis(x, y, deg):
    if deg == 0:
        return np.ones((len(x), 1), float)
    if deg == 1:
        return np.column_stack([np.ones(len(x)), x, y])
    return np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])


def _fit_candidate(rx, ry, du, dv, wob, h, deg, seed):
    r = np.hypot(rx, ry)
    rmax = min(2.85 * h, 61.0)
    sel = r < rmax
    if np.count_nonzero(sel) < (2 if deg == 0 else 4):
        return None
    x = rx[sel] / h
    y = ry[sel] / h
    X = _basis(x, y, deg)
    D = np.column_stack([du[sel], dv[sel]])
    base = np.exp(-0.5 * (r[sel] / h) ** 2) * wob[sel]
    if base.sum() < 1e-9:
        return None

    nb = X.shape[1]
    pen = np.zeros(nb, float)
    if deg >= 1:
        pen[1:3] = 4e-4
    if deg >= 2:
        pen[3:6] = 6e-3

    coef = np.zeros((nb, 2), float)
    coef[0, 0] = float(seed[0])
    coef[0, 1] = float(seed[1])

    w = base.copy()
    for _ in range(6):
        pred = X @ coef
        err = pred - D
        ee = np.hypot(err[:, 0], err[:, 1])
        sc = max(0.18, 1.4826 * float(np.median(ee)))
        robust = 1.0 / (1.0 + (ee / (2.45 * sc)) ** 2)
        w = base * robust
        sw = max(float(w.sum()), 1e-12)
        A = X.T @ (X * w[:, None]) + np.diag(pen * sw)
        A += np.eye(nb) * (1e-8 * float(np.trace(A)) / nb + 1e-11)
        rhs = X.T @ (w[:, None] * D)
        try:
            coef = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
        if not np.all(np.isfinite(coef)):
            return None

    pred = X @ coef
    err = pred - D
    ee = np.hypot(err[:, 0], err[:, 1])
    sc = max(0.16, 1.4826 * float(np.median(ee)))
    robust = 1.0 / (1.0 + (ee / (2.45 * sc)) ** 2)
    w = base * robust
    sw = float(w.sum())
    if sw < 1e-10:
        return None
    neff = sw * sw / max(float((w * w).sum()), 1e-12)
    if neff < (nb * 0.65 + 1.2):
        return None

    A = X.T @ (X * w[:, None]) + np.diag(pen * sw)
    A += np.eye(nb) * (1e-9 * float(np.trace(A)) / nb + 1e-12)
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return None

    hv = w * np.einsum('ij,jk,ik->i', X, Ainv, X)
    hv = np.clip(hv, 0.0, 0.93)
    loo = ee / np.maximum(1.0 - hv, 1e-3)
    score = float(np.sum(w * loo * loo) / sw)
    if not np.isfinite(score):
        return None

    u = float(coef[0, 0])
    v = float(coef[0, 1])
    if deg == 2:
        cm = 8.25 / (h * h)
        u += float((coef[3, 0] + coef[5, 0]) * cm)
        v += float((coef[3, 1] + coef[5, 1]) * cm)
    if (not np.isfinite(u)) or (not np.isfinite(v)):
        return None
    if abs(u) > 9.6 or abs(v) > 9.6:
        return None
    return score, u, v


def _fallback(P, Q):
    for w in (48, 34):
        got = _probe_scale(P, Q, [(64, 64)], w, R=10)
        if got:
            return float(got[0][2]), float(got[0][3])
    return 0.0, 0.0


def estimate(A, B, G):
    MA, P = _prep(A, G)
    MB, Q = _prep(B, G)
    if P.sum() < 1e-8 or Q.sum() < 1e-8:
        return _fallback(P, Q)

    mx = ndi.maximum_filter(MA, size=3, mode='nearest')
    mask = (MA >= mx) & (MA > 1.48)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False
    nstrong = int(np.count_nonzero(mask))

    if nstrong < 55:
        wgrid = 38
        cvals = [30, 47, 64, 81, 98]
        R = 9
        five = True
    elif nstrong < 145:
        wgrid = 28
        cvals = [23, 37, 50, 64, 78, 91, 105]
        R = 9
        five = False
    elif nstrong < 320:
        wgrid = 22
        cvals = [23, 37, 50, 64, 78, 91, 105]
        R = 9
        five = False
    else:
        wgrid = 18
        cvals = [23, 37, 50, 64, 78, 91, 105]
        R = 8
        five = False

    centers = [(cy, cx) for cy in cvals for cx in cvals]
    nodes = _probe_scale(P, Q, centers, wgrid, R=R)

    # One finer central probe helps when a broad probe straddles a shear.
    nodes += _probe_scale(P, Q, [(64, 64)], 17, R=9)
    if len(nodes) < 8:
        u0, v0 = _fallback(P, Q)
        return float(u0), float(v0)

    ya = np.array([z[0] for z in nodes], float)
    xa = np.array([z[1] for z in nodes], float)
    du = np.array([z[2] for z in nodes], float)
    dv = np.array([z[3] for z in nodes], float)
    wob = np.array([z[4] for z in nodes], float)

    med = float(np.median(wob))
    wob = np.clip(wob / (med + 1e-9), 0.04, 8.0)
    rx = xa - 63.5
    ry = ya - 63.5
    r = np.hypot(rx, ry)

    # Several initial displacement modes: central probes, nearby average, wider average.
    seeds = []
    central = np.where(r < 6.0)[0]
    if len(central):
        order = central[np.argsort(-wob[central])]
        for idx in order[:2]:
            seeds.append((du[idx], dv[idx]))
    near = r < 23.0
    if np.any(near):
        ww = wob[near]
        seeds.append((float((ww * du[near]).sum() / ww.sum()),
                      float((ww * dv[near]).sum() / ww.sum())))
    wide = r < 38.0
    if np.any(wide):
        ww = wob[wide] * np.exp(-0.5 * (r[wide] / 28.0) ** 2)
        seeds.append((float((ww * du[wide]).sum() / ww.sum()),
                      float((ww * dv[wide]).sum() / ww.sum())))
    if not seeds:
        seeds.append((float((wob * du).sum() / wob.sum()),
                      float((wob * dv).sum() / wob.sum())))

    uniq = []
    for s in seeds:
        ok = True
        for q in uniq:
            if (s[0] - q[0]) ** 2 + (s[1] - q[1]) ** 2 < 0.20 ** 2:
                ok = False
                break
        if ok:
            uniq.append(s)
        if len(uniq) >= 3:
            break
    seeds = uniq

    if five:
        params = [(18, 0), (24, 1), (34, 1), (46, 1), (30, 2), (42, 2), (54, 2)]
    else:
        params = [(16, 0), (20, 1), (30, 1), (40, 1), (24, 2), (34, 2), (46, 2)]

    fits = []
    for h, deg in params:
        best = None
        for seed in seeds:
            res = _fit_candidate(rx, ry, du, dv, wob, float(h), deg, seed)
            if res is None:
                continue
            if best is None or res[0] < best[0]:
                best = res
        if best is not None:
            fits.append((best[0], best[1], best[2], h, deg))

    if not fits:
        u0, v0 = _fallback(P, Q)
        return float(np.clip(u0, -8.8, 8.8)), float(np.clip(v0, -8.8, 8.8))

    fits.sort(key=lambda z: z[0])
    s0, u0, v0, h0, d0 = fits[0]

    # Average nearly equivalent, mutually consistent fits to reduce selection jitter.
    us = [u0]
    vs = [v0]
    ws = [1.0]
    for sc, uu, vv, hh, dd in fits[1:]:
        if sc <= s0 + 0.012 and (uu - u0) ** 2 + (vv - v0) ** 2 < 0.55 ** 2:
            ww = float(np.exp(-(sc - s0) / 0.012))
            us.append(uu)
            vs.append(vv)
            ws.append(ww)
    wsum = float(np.sum(ws))
    u = float(np.sum(np.array(ws) * np.array(us)) / wsum)
    v = float(np.sum(np.array(ws) * np.array(vs)) / wsum)

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 9.2 or abs(v) > 9.2:
        u, v = _fallback(P, Q)
    return float(np.clip(u, -8.8, 8.8)), float(np.clip(v, -8.8, 8.8))
