import numpy as np
from scipy import ndimage as nd

N128 = 128
C0 = 63.5
YF, XF = np.mgrid[:N128, :N128].astype(float)
RX = XF - C0
RY = YF - C0
RF2 = RX * RX + RY * RY
QF = np.maximum(np.abs(RX), np.abs(RY))
MASK_A = QF <= 11.8
MASK_B = QF <= 19.5

N = 48
YN, XN = np.mgrid[:N, :N].astype(float)
R2N = (XN - 23.5) ** 2 + (YN - 23.5) ** 2


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(X, G):
    d = np.asarray(X, float) - np.asarray(G, float)
    d = d - nd.gaussian_filter(d, 4.0)
    med = float(np.median(d))
    mad = 1.4826 * float(np.median(np.abs(d - med))) + 1e-9
    S = nd.gaussian_filter(d, 0.65)
    smed = float(np.median(S))
    smad = 1.4826 * float(np.median(np.abs(S - smed))) + 1e-9
    H = np.clip((S - smed) / smad, -8.0, 8.0)
    sc = 0.5 * float(np.percentile(np.clip(d, 0.0, None), 99.0)) + 1e-6
    L = np.arcsinh(np.clip(d, 0.0, None) / sc)
    return S, smed, smad, H, L


def _cands(HA, HB):
    wa = np.exp(-RF2 / (2.0 * 8.5 ** 2)) * np.clip((13.0 - QF) / 2.0, 0.0, 1.0)
    wb = np.clip((20.0 - QF) / 3.0, 0.0, 1.0)
    ma = float((HA * wa).sum() / (wa.sum() + 1e-12))
    mb = float((HB * wb).sum() / (wb.sum() + 1e-12))
    a = (HA - ma) * wa
    b = (HB - mb) * wb
    c = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b), s=(N128, N128))
    ).real
    R = 18
    cen = N128 // 2
    S = c[cen - R:cen + R + 1, cen - R:cen + R + 1]
    smax = float(S.max())
    out = []
    if smax > 0.0:
        mx = nd.maximum_filter(S, size=3)
        pk = (S == mx) & (S > 0.16 * smax)
        pk[[0, -1], :] = False
        pk[:, [0, -1]] = False
        ii, jj = np.nonzero(pk)
        order = np.argsort(-S[ii, jj]) if len(ii) else []
        for k in order[:14]:
            i = int(ii[k]); j = int(jj[k])
            u = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
            v = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
            if all((u - p) ** 2 + (v - q) ** 2 > 1.7 ** 2 for p, q in out):
                out.append((float(u), float(v)))
            if len(out) >= 6:
                break
    if not out:
        i, j = np.unravel_index(np.argmax(S), S.shape)
        out.append((float(j - R), float(i - R)))
    if all(u * u + v * v > 1.5 ** 2 for u, v in out):
        out.append((0.0, 0.0))
    return out[:7]


def _sub(l, m, r):
    if m <= 1e-12:
        return 0.0
    if l > 0.035 * m and r > 0.035 * m:
        l, m, r = np.log(l), np.log(m), np.log(r)
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _detect(S, med, mad, mask, cap):
    thr = med + 2.15 * mad
    mx = nd.maximum_filter(S, size=3)
    pk = (S == mx) & (S > thr) & mask
    ii, jj = np.nonzero(pk)
    if len(ii) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    vals = S[ii, jj]
    if len(ii) > cap:
        o = np.argsort(-vals)[:cap]
        ii, jj, vals = ii[o], jj[o], vals[o]
    ys = np.empty(len(ii))
    xs = np.empty(len(ii))
    for k in range(len(ii)):
        i = int(ii[k]); j = int(jj[k])
        m = max(float(S[i, j] - med), 1e-12)
        l = max(float(S[i, j - 1] - med), 0.0)
        r = max(float(S[i, j + 1] - med), 0.0)
        u = max(float(S[i - 1, j] - med), 0.0)
        d = max(float(S[i + 1, j] - med), 0.0)
        xs[k] = j + _sub(l, m, r)
        ys[k] = i + _sub(u, m, d)
    return ys, xs, np.maximum(vals - med, 1e-9)


def _greedy_match(A, B, d, gate):
    pred = A + d
    D2 = ((pred[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    jb = np.argmin(D2, axis=1)
    dm = np.sqrt(D2[np.arange(len(A)), jb])
    order = np.argsort(dm)
    used = np.zeros(len(B), dtype=bool)
    mi = []
    mj = []
    for idx in order:
        if dm[idx] >= gate:
            break
        j = int(jb[idx])
        if not used[j]:
            used[j] = True
            mi.append(int(idx)); mj.append(j)
    return np.asarray(mi, int), np.asarray(mj, int)


def _ptv(ays, axs, aq, bys, bxs, bq, cands):
    if len(ays) < 1 or len(bys) < 1:
        return None
    A = np.column_stack([axs, ays])
    B = np.column_stack([bxs, bys])
    na = len(A); nb = len(B)
    d = np.zeros((na, 2))
    best = np.full(na, 1e18)
    for cu, cv in cands:
        c = np.array([cu, cv])
        pred = A + c
        D2 = ((pred[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        dm = D2.min(axis=1)
        upd = dm < best
        best[upd] = dm[upd]
        d[upd, 0] = cu
        d[upd, 1] = cv

    rho = float(np.clip(na / 576.0, 0.006, 0.13))
    sig = float(np.clip(0.55 / np.sqrt(rho), 4.2, 8.5))

    for k, gate in enumerate((3.0, 2.2, 1.6, 1.3)):
        mi, mj = _greedy_match(A, B, d, gate)
        if len(mi) == 0:
            continue
        M = B[mj] - A[mi]
        Dmat = ((A[:, None, :] - A[mi][None, :, :]) ** 2).sum(-1)
        Ksp = np.exp(-Dmat / (2.0 * sig * sig))
        sd = 1.7 if k < 2 else 1.05
        diff = M[None, :, :] - d[:, None, :]
        Kd = np.exp(-(diff * diff).sum(-1) / (2.0 * sd * sd)) + 0.018
        W = Ksp * Kd
        sw = W.sum(axis=1)
        upd = sw > 1e-8
        d[upd] = (W[upd] @ M) / sw[upd, None]

    mi, mj = _greedy_match(A, B, d, 1.25)
    if len(mi) < 2:
        return None
    M = B[mj] - A[mi]
    res = np.linalg.norm(M - d[mi], axis=1)
    ok = res < 0.95
    mi = mi[ok]; mj = mj[ok]; M = M[ok]; res = res[ok]
    if len(mi) < 1:
        return None

    xa = axs[mi] - C0
    ya = ays[mi] - C0
    xb = bxs[mj] - C0
    yb = bys[mj] - C0
    qb = np.maximum(np.abs(xb), np.abs(yb))
    wa = np.exp(-(xa * xa + ya * ya) / (2.0 * 5.5 ** 2))
    wb = np.clip((17.0 - qb) / 4.0, 0.0, 1.0)
    wq = np.exp(-0.5 * (res / 0.48) ** 2)
    qa = np.clip(aq[mi] / (np.median(aq[mi]) + 1e-9), 0.25, 3.0) ** 0.25
    qbb = np.clip(bq[mj] / (np.median(bq[mj]) + 1e-9), 0.25, 3.0) ** 0.25
    w = wa * wb * wq * qa * qbb
    sw = float(w.sum())
    if sw <= 1e-8:
        return None
    u = float((w * M[:, 0]).sum() / sw)
    v = float((w * M[:, 1]).sum() / sw)
    neff = sw * sw / (float((w * w).sum()) + 1e-12)
    mr = float((w * res).sum() / sw)
    return u, v, neff, mr


def _lk_stage(a, cb, u, v, sig, its, ax, ay):
    w0 = np.exp(-R2N / (2.0 * sig * sig))
    sw0 = float(w0.sum()) + 1e-12
    for _ in range(its):
        yy = YN + v
        xx = XN + u
        bw = nd.map_coordinates(cb, [yy, xx], order=3, mode='nearest', prefilter=False)
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - a
        inside = (yy >= 0.0) & (yy <= N - 1.0) & (xx >= 0.0) & (xx <= N - 1.0)
        sc = np.sqrt(float((w0 * r * r).sum()) / sw0) + 1e-8
        w = w0 * inside / (1.0 + (r / (2.2 * sc)) ** 2)
        Hxx = float((w * gx * gx).sum())
        Hxy = float((w * gx * gy).sum())
        Hyy = float((w * gy * gy).sum())
        tr = Hxx + Hyy
        Hxx += 1.2e-3 * tr + 1e-10
        Hyy += 1.2e-3 * tr + 1e-10
        Hxy += 1e-12
        rx = float((w * gx * r).sum())
        ry = float((w * gy * r).sum())
        det = Hxx * Hyy - Hxy * Hxy
        if abs(det) < 1e-14:
            break
        du = -(Hyy * rx - Hxy * ry) / det
        dv = -(-Hxy * rx + Hxx * ry) / det
        du = float(np.clip(du, -1.0, 1.0))
        dv = float(np.clip(dv, -1.0, 1.0))
        u += du; v += dv
        if abs(du) + abs(dv) < 1e-3:
            break
    return u, v


def _lk_cost(A, B, u, v, sig):
    cb = nd.spline_filter(B, 3, mode='nearest')
    bw = nd.map_coordinates(cb, [YN + v, XN + u], order=3, mode='nearest', prefilter=False)
    r = bw - A
    W = np.exp(-R2N / (2.0 * sig * sig))
    sw = float(W.sum()) + 1e-12
    sc = np.sqrt(float((W * A * A).sum()) / sw) + 1e-8
    inside = (YN + v >= 0.0) & (YN + v <= N - 1.0) & (XN + u >= 0.0) & (XN + u <= N - 1.0)
    return float((W * inside * np.log1p((r / (2.0 * sc)) ** 2)).sum() / sw)


def _lk_fallback(LA, LB, cands):
    A = LA[40:88, 40:88]
    B = LB[40:88, 40:88]
    best = None
    for cu, cv in cands[:6]:
        u = float(np.clip(cu, -20.0, 20.0))
        v = float(np.clip(cv, -20.0, 20.0))
        for sg, its in ((1.35, 5), (0.65, 4)):
            a = nd.gaussian_filter(A, sg)
            b = nd.gaussian_filter(B, sg)
            cb = nd.spline_filter(b, 3, mode='nearest')
            ay, ax = np.gradient(a)
            u, v = _lk_stage(a, cb, u, v, 6.0, its, ax, ay)
        e = _lk_cost(A, B, u, v, 6.5)
        if best is None or e < best[0] - 1e-9:
            best = (e, u, v)
    _, u, v = best
    a = A
    cb = nd.spline_filter(B, 3, mode='nearest')
    ay, ax = np.gradient(a)
    u, v = _lk_stage(A, cb, u, v, 7.5, 5, ax, ay)
    return float(u), float(v)


def estimate(A, B, G):
    SA, meda, mada, HA, LA = _prep(A, G)
    SB, medb, madb, HB, LB = _prep(B, G)
    cands = _cands(HA, HB)

    ays, axs, aq = _detect(SA, meda, mada, MASK_A, 220)
    bys, bxs, bq = _detect(SB, medb, madb, MASK_B, 460)

    pt = _ptv(ays, axs, aq, bys, bxs, bq, cands)
    if pt is not None:
        up, vp, neff, mr = pt
        conf = np.exp(-(mr / 0.48) ** 2)
        w = float(conf * np.clip((neff - 1.0) / 3.0, 0.0, 1.0))
        if w >= 0.97:
            return up, vp
    else:
        up = vp = 0.0
        w = 0.0

    ul, vl = _lk_fallback(LA, LB, cands)
    if w <= 1e-6:
        return ul, vl
    return float(w * up + (1.0 - w) * ul), float(w * vp + (1.0 - w) * vl)
