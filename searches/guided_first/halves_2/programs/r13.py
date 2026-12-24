import numpy as np
from scipy import ndimage as ndi
from scipy import signal
from scipy.optimize import linear_sum_assignment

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
            out.append((float(cy - 0.5), float(cx - 0.5), dx, dy, info))
    return out


def _fallback(P, Q):
    for w in (52, 40, 30, 20):
        got = _probe_scale(P, Q, [(64, 64)], w, R=10)
        if got:
            return float(got[0][2]), float(got[0][3])
    return 0.0, 0.0


def _detect(M, thr=1.65):
    mx = ndi.maximum_filter(M, size=3, mode='nearest')
    mask = (M >= mx) & (M > thr)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) < 24:
        mask = (M >= mx) & (M > 1.08)
        mask[:4, :] = False
        mask[-4:, :] = False
        mask[:, :4] = False
        mask[:, -4:] = False
        ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        z = np.zeros(0)
        return z, z, z

    c = M[ys, xs]
    q0 = np.log(np.maximum(c, 1e-5))
    l = np.log(np.maximum(M[ys, xs - 1], 0.14 * c))
    r = np.log(np.maximum(M[ys, xs + 1], 0.14 * c))
    u = np.log(np.maximum(M[ys - 1, xs], 0.14 * c))
    d = np.log(np.maximum(M[ys + 1, xs], 0.14 * c))

    dx = np.zeros_like(c)
    dy = np.zeros_like(c)
    den = l - 2.0 * q0 + r
    ok = den < -1e-7
    dx[ok] = np.clip(0.5 * (l[ok] - r[ok]) / den[ok], -0.72, 0.72)
    den = u - 2.0 * q0 + d
    ok = den < -1e-7
    dy[ok] = np.clip(0.5 * (u[ok] - d[ok]) / den[ok], -0.72, 0.72)
    return ys.astype(float) + dy, xs.astype(float) + dx, c


def _cap(ya, xa, ca, radius, limit):
    if len(ya) == 0:
        return ya, xa, ca
    r2 = (xa - 63.5) ** 2 + (ya - 63.5) ** 2
    keep = r2 < radius * radius
    ya, xa, ca = ya[keep], xa[keep], ca[keep]
    if len(ya) > limit:
        score = ca * np.exp(-0.5 * ((xa - 63.5) ** 2 + (ya - 63.5) ** 2) / (43.0 ** 2))
        idx = np.argsort(-score)[:limit]
        ya, xa, ca = ya[idx], xa[idx], ca[idx]
    return ya, xa, ca


def _node_field(ya, xa, du, dv, w, sigma=9.5):
    WT = np.zeros((128, 128), float)
    SU = np.zeros((128, 128), float)
    SV = np.zeros((128, 128), float)
    sw = float(np.sum(w))
    if sw < 1e-12:
        return np.zeros((128, 128), float), np.zeros((128, 128), float)
    iy = np.clip(np.rint(ya).astype(int), 0, 127)
    ix = np.clip(np.rint(xa).astype(int), 0, 127)
    np.add.at(WT, (iy, ix), w)
    np.add.at(SU, (iy, ix), w * du)
    np.add.at(SV, (iy, ix), w * dv)
    mu = float(np.sum(w * du) / sw)
    mv = float(np.sum(w * dv) / sw)
    gw = ndi.gaussian_filter(WT, sigma, mode='nearest')
    gu = ndi.gaussian_filter(SU, sigma, mode='nearest')
    gv = ndi.gaussian_filter(SV, sigma, mode='nearest')
    eps = 1e-4
    U = (gu + eps * mu) / (gw + eps)
    V = (gv + eps * mv) / (gw + eps)
    return U, V


def _assign(ya, xa, ca, yb, xb, cb, U, V, gate):
    na, nb = len(ya), len(yb)
    if na == 0 or nb == 0:
        z = np.zeros(0)
        return z, z, z, z, z, z

    pu = ndi.map_coordinates(U, [ya, xa], order=1, mode='nearest')
    pv = ndi.map_coordinates(V, [ya, xa], order=1, mode='nearest')
    py = ya + pv
    px = xa + pu
    d2 = (yb[None, :] - py[:, None]) ** 2 + (xb[None, :] - px[:, None]) ** 2
    lr = np.log((ca[:, None] + 0.45) / (cb[None, :] + 0.45))
    cost = d2 + 0.12 * lr * lr
    g2 = gate * gate
    cost = np.where(d2 <= 1.45 * g2, cost, g2 + 2.0)

    M = np.concatenate([cost, np.full((na, na), g2, float)], axis=1)
    rows, cols = linear_sum_assignment(M)
    sel = cols < nb
    rows, cols = rows[sel], cols[sel]
    if len(rows) == 0:
        z = np.zeros(0)
        return z, z, z, z, z, z
    ok = d2[rows, cols] < g2
    rows, cols = rows[ok], cols[ok]
    if len(rows) == 0:
        z = np.zeros(0)
        return z, z, z, z, z, z

    du = xb[cols] - xa[rows]
    dv = yb[cols] - ya[rows]
    return ya[rows], xa[rows], du, dv, ca[rows], cb[cols]


def _prior_field(ya, xa, du, dv, ca, cb, baseU, baseV, dens):
    if len(ya) < 4:
        return baseU.copy(), baseV.copy()
    pu = ndi.map_coordinates(baseU, [ya, xa], order=1, mode='nearest')
    pv = ndi.map_coordinates(baseV, [ya, xa], order=1, mode='nearest')
    ru, rv = du - pu, dv - pv
    rr = np.hypot(ru, rv)
    sc = max(0.35, 1.4826 * float(np.median(rr)))
    w = np.clip(np.sqrt(np.maximum(ca, 0.35) * np.maximum(cb, 0.35)) / 2.0,
                0.25, 2.5)
    w /= (1.0 + (rr / (3.2 * sc)) ** 2)

    iy = np.clip(np.rint(ya).astype(int), 0, 127)
    ix = np.clip(np.rint(xa).astype(int), 0, 127)
    WT = np.zeros((128, 128), float)
    SU = np.zeros((128, 128), float)
    SV = np.zeros((128, 128), float)
    np.add.at(WT, (iy, ix), w)
    np.add.at(SU, (iy, ix), w * ru)
    np.add.at(SV, (iy, ix), w * rv)

    sig = np.sqrt(15.0 / (2.0 * np.pi * max(dens, 0.0012)))
    sig = float(np.clip(sig, 7.5, 19.0))
    gw = ndi.gaussian_filter(WT, sig, mode='nearest')
    gu = ndi.gaussian_filter(SU, sig, mode='nearest')
    gv = ndi.gaussian_filter(SV, sig, mode='nearest')
    eps = 1e-5
    U = np.clip(baseU + gu / (gw + eps), -8.6, 8.6)
    V = np.clip(baseV + gv / (gw + eps), -8.6, 8.6)
    return U, V


def _particle_cells(ya, xa, du, dv, ca, cb):
    if len(ya) < 4:
        return [], [], [], [], []
    rx = xa - 63.5
    ry = ya - 63.5
    keep = (rx * rx + ry * ry) < 56.0 * 56.0
    if np.count_nonzero(keep) < 4:
        return [], [], [], [], []
    ya, xa = ya[keep], xa[keep]
    du, dv = du[keep], dv[keep]
    ca, cb = ca[keep], cb[keep]

    amp = np.clip(np.sqrt(np.maximum(ca, 0.2) * np.maximum(cb, 0.2)) / 2.0,
                  0.35, 2.5)
    cell = 8.0
    ix = np.floor((xa - 63.5 + 4.0) / cell).astype(int)
    iy = np.floor((ya - 63.5 + 4.0) / cell).astype(int)
    key = (iy + 32) * 128 + (ix + 32)
    uniq = np.unique(key)

    oy, ox, od, oe, ow = [], [], [], [], []
    for k in uniq:
        idx = np.where(key == k)[0]
        n = len(idx)
        sw = float(amp[idx].sum())
        if sw < 1e-8:
            continue
        am = sw / n
        wt = min(1.6, 0.50 * np.sqrt(float(n)) * min(float(am), 1.8))
        wt = max(wt, 0.12)
        oy.append(float((ya[idx] * amp[idx]).sum() / sw))
        ox.append(float((xa[idx] * amp[idx]).sum() / sw))
        od.append(float((du[idx] * amp[idx]).sum() / sw))
        oe.append(float((dv[idx] * amp[idx]).sum() / sw))
        ow.append(wt)
    return oy, ox, od, oe, ow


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


def _make_seeds(pya, pxa, pdu, pdv, pw):
    if len(pya) == 0:
        return [(0.0, 0.0)]
    rx = pxa - 63.5
    ry = pya - 63.5
    r = np.hypot(rx, ry)
    seeds = []
    central = np.where(r < 6.0)[0]
    if len(central):
        order = central[np.argsort(-pw[central])]
        for idx in order[:2]:
            seeds.append((pdu[idx], pdv[idx]))
    near = r < 23.0
    if np.any(near):
        ww = pw[near]
        seeds.append((float((ww * pdu[near]).sum() / ww.sum()),
                      float((ww * pdv[near]).sum() / ww.sum())))
    wide = r < 38.0
    if np.any(wide):
        ww = pw[wide] * np.exp(-0.5 * (r[wide] / 28.0) ** 2)
        seeds.append((float((ww * pdu[wide]).sum() / ww.sum()),
                      float((ww * pdv[wide]).sum() / ww.sum())))
    if not seeds:
        seeds.append((float((pw * pdu).sum() / pw.sum()),
                      float((pw * pdv).sum() / pw.sum())))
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
    return uniq


def estimate(A, B, G):
    MA, P = _prep(A, G)
    MB, Q = _prep(B, G)
    if P.sum() < 1e-8 or Q.sum() < 1e-8:
        u0, v0 = _fallback(P, Q)
        return float(u0), float(v0)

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
    nodes = _probe_scale(P, Q, centers, wgrid, R=9)

    # Extra small probes around the centre improve sharp shear/vortex resolution.
    nodes += _probe_scale(P, Q, [(64, 64)], 17, R=9)
    if nstrong < 95:
        nodes += _probe_scale(P, Q, [(64, 47), (64, 81), (47, 64), (81, 64)], 24, R=9)
    if nstrong >= 320:
        nodes += _probe_scale(P, Q, [(64, 64)], 13, R=9)
    if nstrong >= 480:
        nodes += _probe_scale(P, Q, [(64, 54), (64, 74), (54, 64), (74, 64)], 14, R=9)

    if len(nodes) < 8:
        u0, v0 = _fallback(P, Q)
        return float(np.clip(u0, -8.8, 8.8)), float(np.clip(v0, -8.8, 8.8))

    pya = np.array([z[0] for z in nodes], float)
    pxa = np.array([z[1] for z in nodes], float)
    pdu = np.array([z[2] for z in nodes], float)
    pdv = np.array([z[3] for z in nodes], float)
    pw = np.array([z[4] for z in nodes], float)
    medw = float(np.median(pw))
    pw = np.clip(pw / (medw + 1e-9), 0.04, 8.0)

    # Conservative particle correspondence, pooled into spatial cells.
    cya, cxa, cdu, cdv, cw = [], [], [], [], []
    ya0, xa0, ca0 = _detect(MA)
    yb0, xb0, cb0 = _detect(MB)
    if len(ya0) >= 6 and len(yb0) >= 6:
        dens = max(len(ya0), 8) / 16384.0
        ya, xa, ca = _cap(ya0, xa0, ca0, 57.0, 180)
        yb, xb, cb = _cap(yb0, xb0, cb0, 67.0, 220)
        if len(ya) >= 6 and len(yb) >= 6:
            U0, V0 = _node_field(pya, pxa, pdu, pdv, pw, sigma=9.5)
            m1 = _assign(ya, xa, ca, yb, xb, cb, U0, V0, 3.70)
            if len(m1[0]) >= 5:
                U1, V1 = _prior_field(m1[0], m1[1], m1[2], m1[3],
                                      m1[4], m1[5], U0, V0, dens)
                U1 = 0.35 * U0 + 0.65 * U1
                V1 = 0.35 * V0 + 0.65 * V1
                m2 = _assign(ya, xa, ca, yb, xb, cb, U1, V1, 2.75)
                if len(m2[0]) >= max(10, len(m1[0]) // 3):
                    m = m2
                else:
                    m = m1
                cya, cxa, cdu, cdv, cw = _particle_cells(
                    m[0], m[1], m[2], m[3], m[4], m[5])

    seeds = _make_seeds(pya, pxa, pdu, pdv, pw)

    if len(cya) > 0:
        ya_all = np.concatenate([pya, np.asarray(cya, float)])
        xa_all = np.concatenate([pxa, np.asarray(cxa, float)])
        du_all = np.concatenate([pdu, np.asarray(cdu, float)])
        dv_all = np.concatenate([pdv, np.asarray(cdv, float)])
        wob_all = np.concatenate([pw, np.asarray(cw, float)])
    else:
        ya_all, xa_all, du_all, dv_all, wob_all = pya, pxa, pdu, pdv, pw

    rx = xa_all - 63.5
    ry = ya_all - 63.5

    if five:
        params = [(18, 0), (24, 1), (34, 1), (46, 1), (30, 2), (42, 2), (54, 2)]
    else:
        params = [(16, 0), (20, 1), (30, 1), (40, 1), (24, 2), (34, 2), (46, 2)]

    fits = []
    for h, deg in params:
        best = None
        for seed in seeds:
            res = _fit_candidate(rx, ry, du_all, dv_all, wob_all,
                                 float(h), deg, seed)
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
