import numpy as np
from scipy import ndimage as ndi
from scipy import signal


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
    P = np.minimum(np.maximum(M - 0.11, 0.0), 10.0)
    return M, P


def _corr_centroid(C):
    # Mild smoothing makes the mass centroid much less sensitive to noise
    # without moving the centre of a symmetric correlation kernel.
    Cs = ndi.gaussian_filter(C, 1.0, mode='nearest')
    med = float(np.median(Cs))
    mad = 1.4826 * float(np.median(np.abs(Cs - med)))
    if (not np.isfinite(mad)) or mad < 1e-9:
        mad = 1e-9
    j, i = np.unravel_index(np.argmax(Cs), Cs.shape)
    pk_s = float(Cs[j, i])
    if (pk_s - med) < 2.7 * mad:
        return None
    thr = med + max(1.25 * mad, 0.12 * (pk_s - med))
    mask = Cs > thr
    lab, n = ndi.label(mask)
    if n <= 0:
        return None
    idx = np.arange(1, n + 1)
    Z = np.maximum(Cs - thr, 0.0)
    masses = np.asarray(ndi.sum(Z, lab, index=idx), float)
    maxs = np.asarray(ndi.maximum(Cs, lab, index=idx), float)
    keep = maxs >= med + max(0.28 * (pk_s - med), 3.0 * mad)
    keep &= masses > 1e-10
    pl = int(lab[j, i])
    if pl > 0:
        keep[pl - 1] = True
    if not np.any(keep):
        return None
    lut = np.zeros(n + 1, bool)
    lut[idx[keep]] = True
    sel = lut[lab]
    w = Z[sel]
    mt = float(w.sum())
    if mt <= 1e-12:
        return None
    R = (C.shape[0] - 1) // 2
    dg = np.arange(-R, R + 1, dtype=float)
    DY, DX = np.meshgrid(dg, dg, indexing='ij')
    dy = float((Z[sel] * DY[sel]).sum() / mt)
    dx = float((Z[sel] * DX[sel]).sum() / mt)
    if (not np.isfinite(dx)) or (not np.isfinite(dy)):
        return None
    raw_pk = float(C[j, i])
    return dy, dx, raw_pk, True


def _probe_centroid(P, Q, centers, w, R=10):
    h = w // 2
    sigma = max(2.0, 0.28 * w)
    off = np.arange(w, dtype=float) - (w - 1) / 2.0
    gw = np.exp(-0.5 * (off / sigma) ** 2)
    W = gw[:, None] * gw[None, :]
    SW = float(W.sum())
    varw = float((gw * off * off).sum() / max(gw.sum(), 1e-12))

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
        if (y0b < 0 or x0b < 0 or y1b > 128 or x1b > 128):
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
        C = num / (SW * np.sqrt(np.maximum(vAw * vBw, 1e-14)) + 1e-12)

        got = _corr_centroid(C)
        if got is None:
            continue
        dy, dx, pk, ok = got
        dx = float(np.clip(dx, -8.9, 8.9))
        dy = float(np.clip(dy, -8.9, 8.9))
        pkc = float(np.clip(pk, 0.0, 1.4))
        info = min(vAsum, 3200.0) * pkc * pkc
        if info > 1e-9:
            out.append((float(cy - 0.5), float(cx - 0.5), dx, dy, info, varw))
    return out


def _fallback(P, Q):
    for w in (52, 40, 30, 20):
        got = _probe_centroid(P, Q, [(64, 64)], w, R=10)
        if got:
            return float(got[0][2]), float(got[0][3])
    return 0.0, 0.0


def _fit_candidate(rx, ry, du, dv, wob, s2, h, deg, seed):
    r = np.hypot(rx, ry)
    rmax = min(2.85 * h, 61.0)
    sel = r < rmax
    if np.count_nonzero(sel) < (2 if deg == 0 else 4):
        return None
    x = rx[sel] / h
    y = ry[sel] / h
    s2s = s2[sel]

    if deg == 0:
        X = np.ones((len(x), 1), float)
        s2ref = 0.0
    elif deg == 1:
        X = np.column_stack([np.ones(len(x)), x, y])
        s2ref = 0.0
    else:
        # The centroid of a Gaussian probe is the true field plus
        # s2 * Laplacian/2.  Model differences from a reference variance
        # here; the constant reference part is removed after fitting.
        s2ref = float(np.median(s2s))
        ds = (s2s - s2ref) / (h * h)
        X = np.column_stack([np.ones(len(x)), x, y,
                             x * x + ds, x * y, y * y + ds])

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
        fac = (8.25 - s2ref) / (h * h)
        u += float((coef[3, 0] + coef[5, 0]) * fac)
        v += float((coef[3, 1] + coef[5, 1]) * fac)
    if (not np.isfinite(u)) or (not np.isfinite(v)):
        return None
    if abs(u) > 9.6 or abs(v) > 9.6:
        return None
    return score, u, v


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
        five = True
    elif nstrong < 145:
        wgrid = 28
        cvals = [25, 38, 51, 64, 77, 90, 103]
        five = False
    elif nstrong < 320:
        wgrid = 22
        cvals = [22, 36, 50, 64, 78, 92, 106]
        five = False
    else:
        wgrid = 18
        cvals = [22, 36, 50, 64, 78, 92, 106]
        five = False

    centers = [(cy, cx) for cy in cvals for cx in cvals]
    nodes = _probe_centroid(P, Q, centers, wgrid, R=10)

    # Add direct central probes only when enough signal exists to support them.
    if nstrong >= 220:
        nodes += _probe_centroid(P, Q, [(64, 64)], 15, R=10)
    if nstrong >= 500:
        nodes += _probe_centroid(P, Q, [(64, 64)], 11, R=10)

    if len(nodes) < 8:
        u0, v0 = _fallback(P, Q)
        return float(np.clip(u0, -8.8, 8.8)), float(np.clip(v0, -8.8, 8.8))

    ya = np.array([z[0] for z in nodes], float)
    xa = np.array([z[1] for z in nodes], float)
    du = np.array([z[2] for z in nodes], float)
    dv = np.array([z[3] for z in nodes], float)
    wob = np.array([z[4] for z in nodes], float)
    s2 = np.array([z[5] for z in nodes], float)

    medw = float(np.median(wob))
    wob = np.clip(wob / (medw + 1e-9), 0.04, 8.0)
    rx = xa - 63.5
    ry = ya - 63.5
    r = np.hypot(rx, ry)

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
            res = _fit_candidate(rx, ry, du, dv, wob, s2, float(h), deg, seed)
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
