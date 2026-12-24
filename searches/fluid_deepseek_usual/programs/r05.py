import numpy as np
from scipy import ndimage as nd

CEN = 63.5
RMAX = 9.0


def _parab(l, m, r):
    d = l - 2.0 * m + r
    ok = d < -1e-12
    q = np.where(ok, 0.5 * (l - r) / np.where(ok, d, -1.0), 0.0)
    return np.clip(q, -0.6, 0.6)


def _clean(U, V, Q):
    foot = np.ones((3, 3), dtype=float)
    foot[1, 1] = 0.0
    qm = float(np.median(Q))
    out = []
    for W in (U, V):
        med = nd.median_filter(W, footprint=foot, mode='nearest')
        dev = np.abs(W - med)
        mad = float(np.median(dev))
        thr = max(1.6, 3.5 * mad + 0.25)
        # replace only weak patches or gross outliers
        bad = (dev > thr) & (Q < qm + 0.10)
        out.append(np.where(bad, med, W))
    return out[0], out[1]


def _grid_flow(a, b):
    n = 6
    w = 44
    R = 9
    cen = np.linspace(22.0, 106.0, n)
    lo = np.clip(np.rint(cen - w / 2.0).astype(int), 0, 128 - w)
    win1 = 0.15 + 0.85 * np.hanning(w)
    win = np.outer(win1, win1)
    ws = float(win.sum())
    P = np.empty((n * n, w, w), dtype=float)
    Q = np.empty((n * n, w, w), dtype=float)
    k = 0
    for y0 in lo:
        for x0 in lo:
            p = a[y0:y0 + w, x0:x0 + w].astype(float)
            q = b[y0:y0 + w, x0:x0 + w].astype(float)
            p = (p - (p * win).sum() / ws) * win
            q = (q - (q * win).sum() / ws) * win
            P[k] = p
            Q[k] = q
            k += 1
    fp = np.fft.rfft2(P)
    fq = np.fft.rfft2(Q)
    c = np.fft.fftshift(np.fft.irfft2(np.conj(fp) * fq, s=(w, w)), axes=(1, 2))
    h = w // 2
    S = c[:, h - R:h + R + 1, h - R:h + R + 1]
    L = 2 * R + 1
    idx = S.reshape(n * n, -1).argmax(axis=1)
    pi = np.clip(idx // L, 1, L - 2)
    pj = np.clip(idx % L, 1, L - 2)
    ar = np.arange(n * n)
    m = S[ar, pi, pj]
    fx = _parab(S[ar, pi, pj - 1], m, S[ar, pi, pj + 1])
    fy = _parab(S[ar, pi - 1, pj], m, S[ar, pi + 1, pj])
    U = (pj - R + fx).reshape(n, n)
    V = (pi - R + fy).reshape(n, n)
    eP = np.einsum('kij,kij->k', P, P)
    eQ = np.einsum('kij,kij->k', Q, Q)
    qual = (m / np.sqrt(eP * eQ + 1e-12)).reshape(n, n)
    U, V = _clean(U, V, qual)
    return U, V, cen


def _detect(D):
    s = nd.gaussian_filter(D, 0.75)
    h = s - nd.gaussian_filter(D, 4.5)
    med = float(np.median(h))
    sig = 1.4826 * float(np.median(np.abs(h - med))) + 1e-9
    thr = med + 2.35 * sig
    mx = nd.maximum_filter(h, size=3, mode='nearest')
    yy, xx = np.nonzero((h == mx) & (h > thr))
    if len(yy) == 0:
        return np.zeros((0, 2)), np.zeros(0), h
    strength = h[yy, xx] - med
    if len(yy) > 1000:
        o = np.argsort(-strength)[:1000]
        yy, xx, strength = yy[o], xx[o], strength[o]
    pad = np.pad(np.maximum(h - med, 0.0), 1, mode='edge')
    Y = yy + 1
    X = xx + 1
    sw = np.zeros(len(yy))
    sy = np.zeros(len(yy))
    sx = np.zeros(len(yy))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            v = pad[Y + dy, X + dx]
            sw += v
            sy += v * dy
            sx += v * dx
    sw = np.maximum(sw, 1e-12)
    oy = np.clip(sy / sw, -0.8, 0.8)
    ox = np.clip(sx / sw, -0.8, 0.8)
    pos = np.stack([yy + oy, xx + ox], axis=1)
    return pos, strength, h


def _patch_corr(ha, hb, ya, xa, yb, xb):
    ry = np.rint(ya).astype(int)
    rx = np.rint(xa).astype(int)
    sy = np.rint(yb).astype(int)
    sx = np.rint(xb).astype(int)
    n = len(ry)
    ok = ((ry >= 4) & (ry <= 123) & (rx >= 4) & (rx <= 123) &
          (sy >= 4) & (sy <= 123) & (sx >= 4) & (sx <= 123))
    corr = np.zeros(n)
    if ok.sum() == 0:
        return corr
    oy, ox = np.mgrid[-3:4, -3:4]
    oy = oy.ravel()
    ox = ox.ravel()
    k = np.nonzero(ok)[0]
    PA = ha[ry[k, None] + oy[None, :], rx[k, None] + ox[None, :]]
    PB = hb[sy[k, None] + oy[None, :], sx[k, None] + ox[None, :]]
    PA = PA - PA.mean(axis=1, keepdims=True)
    PB = PB - PB.mean(axis=1, keepdims=True)
    num = np.einsum('ij,ij->i', PA, PB)
    den = np.sqrt(np.einsum('ij,ij->i', PA, PA) *
                  np.einsum('ij,ij->i', PB, PB) + 1e-12)
    corr[k] = num / den
    return corr


def _match(pa, pb, ha, hb, U, V, cen):
    if len(pa) < 4 or len(pb) < 4:
        return None
    c0 = float(cen[0])
    dc = float(cen[1] - cen[0])
    ra = np.hypot(pa[:, 0] - CEN, pa[:, 1] - CEN)
    rb = np.hypot(pb[:, 0] - CEN, pb[:, 1] - CEN)
    pa = pa[ra <= 62.0]
    pb = pb[rb <= 74.0]
    if len(pa) < 4 or len(pb) < 4:
        return None
    ri = (pa[:, 0] - c0) / dc
    ci = (pa[:, 1] - c0) / dc
    pv = nd.map_coordinates(V, [ri, ci], order=1, mode='nearest')
    pu = nd.map_coordinates(U, [ri, ci], order=1, mode='nearest')
    pred = np.stack([pa[:, 0] + pv, pa[:, 1] + pu], axis=1)

    tol = 2.45
    ia = []
    ib = []
    dd = []
    na, nb = len(pa), len(pb)
    for s in range(0, na, 96):
        e = min(na, s + 96)
        d2 = ((pred[s:e, 0:1] - pb[None, :, 0]) ** 2 +
              (pred[s:e, 1:2] - pb[None, :, 1]) ** 2)
        j = np.argmin(d2, axis=1)
        rows = np.arange(e - s)
        d = np.sqrt(d2[rows, j])
        kp = np.nonzero(d < tol)[0]
        ia.extend((kp + s).tolist())
        ib.extend(j[kp].tolist())
        dd.extend(d[kp].tolist())
    if len(ia) < 4:
        return None
    ia = np.asarray(ia, int)
    ib = np.asarray(ib, int)
    dd = np.asarray(dd)
    o = np.argsort(dd)
    seen = set()
    keep = []
    for q in o:
        j = int(ib[q])
        if j not in seen:
            seen.add(j)
            keep.append(q)
    keep = np.asarray(keep, int)
    ia = ia[keep]
    ib = ib[keep]

    Ap = pa[ia]
    Bp = pb[ib]
    corr = _patch_corr(ha, hb, Ap[:, 0], Ap[:, 1], Bp[:, 0], Bp[:, 1])
    ok = (corr > 0.18) & (np.isfinite(corr))
    # allow weaker verification only when matches are scarce
    if ok.sum() < 6:
        ok = corr > 0.0
    if ok.sum() < 3:
        return None
    Ap, Bp, corr = Ap[ok], Bp[ok], corr[ok]
    du = Bp[:, 1] - Ap[:, 1]
    dv = Bp[:, 0] - Ap[:, 0]
    mag = np.hypot(du, dv)
    ok = mag <= RMAX
    if ok.sum() < 3:
        return None
    return Ap[ok], Bp[ok], du[ok], dv[ok], corr[ok]


def _local_fit(Ap, Bp, du, dv, corr):
    mid = 0.5 * (Ap + Bp)
    dx = mid[:, 1] - CEN
    dy = mid[:, 0] - CEN
    r2 = dx * dx + dy * dy
    # adaptive support: tight kernel if enough close particles
    nclose = int((r2 < 22.0 ** 2).sum())
    sig = 13.0 if nclose >= 10 else (22.0 if nclose >= 5 else 34.0)
    base = np.exp(-r2 / (2.0 * sig * sig)) * np.maximum(corr, 0.05)
    base = base / (base.sum() + 1e-12)
    n = len(du)
    if n >= 10:
        X = np.stack([np.ones(n), dx / 20.0, dy / 20.0], axis=1)
        reg = np.diag([0.0, 0.35, 0.35])
    else:
        X = np.ones((n, 1))
        reg = np.zeros((1, 1))
    w = base.copy()
    bu = np.zeros(X.shape[1])
    bv = np.zeros(X.shape[1])
    for _ in range(5):
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        H = Xw.T @ Xw + reg
        bu = np.linalg.solve(H + np.eye(X.shape[1]) * 1e-8, Xw.T @ (du * sw))
        bv = np.linalg.solve(H + np.eye(X.shape[1]) * 1e-8, Xw.T @ (dv * sw))
        ru = du - X @ bu
        rv = dv - X @ bv
        res = np.hypot(ru, rv)
        w = base / (1.0 + (res / 0.65) ** 2)
    return float(bu[0]), float(bv[0])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    a = A - G
    b = B - G

    # band-passed copies for detection and block-matching only
    ha = nd.gaussian_filter(a, 0.75) - nd.gaussian_filter(a, 4.5)
    hb = nd.gaussian_filter(b, 0.75) - nd.gaussian_filter(b, 4.5)

    U, V, cen = _grid_flow(ha, hb)
    c0 = float(cen[0])
    dc = float(cen[1] - cen[0])
    ic = (CEN - c0) / dc
    ug = float(nd.map_coordinates(U, [[ic], [ic]], order=1, mode='nearest')[0])
    vg = float(nd.map_coordinates(V, [[ic], [ic]], order=1, mode='nearest')[0])

    pa, _, ha_s = _detect(a)
    pb, _, hb_s = _detect(b)

    m = _match(pa, pb, ha_s, hb_s, U, V, cen)
    if m is None:
        u, v = ug, vg
    else:
        Ap, Bp, du, dv, corr = m
        u, v = _local_fit(Ap, Bp, du, dv, corr)

    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = ug, vg
    r = np.hypot(u, v)
    if r > RMAX:
        u *= RMAX / r
        v *= RMAX / r
    return float(u), float(v)
