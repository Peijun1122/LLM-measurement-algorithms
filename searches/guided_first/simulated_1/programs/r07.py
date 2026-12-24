import numpy as np
from scipy import ndimage as nd

CX = CY = 63.5
DELTA = np.sqrt(8.25)  # matches variance of the central 10x10 pixel footprint

def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    d = d - nd.gaussian_filter(d, 4.0)
    return nd.gaussian_filter(d, 0.55)

def _off3(l, m, r):
    if l <= 0.0 or m <= 0.0 or r <= 0.0:
        return 0.0
    ll, lm, lr = np.log(l), np.log(m), np.log(r)
    den = 2.0 * lm - ll - lr
    if den <= 1e-12:
        return 0.0
    return float(np.clip(0.5 * (lr - ll) / den, -0.7, 0.7))

def _sub3(C, ky, kx):
    ax = C[ky, kx - 1:kx + 2]
    ay = C[ky - 1:ky + 2, kx]
    out = []
    for a in (ax, ay):
        mn = float(a.min())
        mx = float(a.max())
        eps = max(mx - mn, 1e-9) * 1e-6 + 1e-12
        v = np.log(np.maximum(a - mn, 0.0) + eps)
        out.append(_off3(float(np.exp(v[0])), float(np.exp(v[1])), float(np.exp(v[2]))))
    return out[0], out[1]

def _fallback(PA, PB):
    yy, xx = np.mgrid[:128, :128].astype(float)
    w = np.exp(-((xx - CX) ** 2 + (yy - CY) ** 2) / (2.0 * 28.0 ** 2))
    a = PA * w
    b = PB - PB.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 9
    Z = C[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    ky, kx = 64 - R + int(j), 64 - R + int(i)
    fx, fy = _sub3(C, ky, kx)
    return float(np.clip(kx - 64 + fx, -9.0, 9.0)), float(np.clip(ky - 64 + fy, -9.0, 9.0))

def _detect(S):
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-9
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.where((S == mx) & (S > med + 2.6 * sig))
    keep = (xs >= 3) & (xs <= 124) & (ys >= 3) & (ys <= 124)
    xs, ys = xs[keep], ys[keep]
    if len(xs) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0), med, sig

    z = (S[ys, xs] - med) / sig
    if len(xs) > 520:
        idx = np.argpartition(z, -520)[-520:]
        xs, ys, z = xs[idx], ys[idx], z[idx]

    gx = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    gy = gx[:, None]
    px, py, amp = [], [], []
    for x, y, zi in zip(xs, ys, z):
        p = S[y - 2:y + 3, x - 2:x + 3]
        if p.shape != (5, 5):
            continue
        base = float(p.min())
        w = np.maximum(p - base, 0.0)
        sw = float(w.sum())
        if sw <= 1e-12:
            continue
        ox = float((w * gx[None, :]).sum() / sw)
        oy = float((w * gy).sum() / sw)
        px.append(float(x) + ox)
        py.append(float(y) + oy)
        amp.append(float(zi))
    return np.asarray(px, float), np.asarray(py, float), np.asarray(amp, float), med, sig

def _coarse_field(PA, PB):
    w = 24
    h = 12
    R = 9
    wb = w + 2 * R
    M = 64
    vals = (-36, -18, 0, 18, 36)
    coords = []
    for dy in vals:
        for dx in vals:
            if dx * dx + dy * dy <= 41.0 * 41.0:
                coords.append((dx, dy))
    n = len(coords)
    Ast = np.zeros((n, M, M), float)
    Bst = np.zeros((n, M, M), float)
    hh = np.hanning(w)
    hann = np.outer(hh, hh)
    hsum = float(hann.sum()) + 1e-12

    for q, (dx, dy) in enumerate(coords):
        xa = 64 + dx - h
        ya = 64 + dy - h
        Ap = PA[ya:ya + w, xa:xa + w].copy()
        Ap -= Ap.mean()
        Ap -= float((Ap * hann).sum() / hsum)
        Ast[q, :w, :w] = Ap * hann
        xb = xa - R
        yb = ya - R
        Bst[q, :wb, :wb] = PB[yb:yb + wb, xb:xb + wb]

    FA = np.fft.fft2(Ast, axes=(-2, -1))
    FB = np.fft.fft2(Bst, axes=(-2, -1))
    C = np.fft.ifft2(np.conj(FA) * FB, axes=(-2, -1)).real

    Z = C[:, 1:18, 1:18]
    flat = Z.reshape(n, -1)
    med = np.median(flat, axis=1)
    mad = 1.4826 * np.median(np.abs(flat - med[:, None]), axis=1) + 1e-12
    best = np.argmax(flat, axis=1)

    gx, gy, gu, gv, gq = [], [], [], [], []
    for q, (dx, dy) in enumerate(coords):
        idx = int(best[q])
        rj = idx // 17
        ci = idx % 17
        ky = R + rj - 8
        kx = R + ci - 8
        peak = float(C[q, ky, kx])
        zsc = (peak - med[q]) / mad[q]
        if zsc < 3.2:
            continue
        fx, fy = _sub3(C[q], ky, kx)
        u = float(np.clip(kx - R + fx, -8.7, 8.7))
        v = float(np.clip(ky - R + fy, -8.7, 8.7))
        gx.append(CX + dx)
        gy.append(CY + dy)
        gu.append(u)
        gv.append(v)
        gq.append(float(np.clip(zsc / 4.0, 0.4, 3.0)))
    return (np.asarray(gx), np.asarray(gy), np.asarray(gu),
            np.asarray(gv), np.asarray(gq))

def _match(Ax, Ay, Az, Bx, By, Bz, pu, pv, gate):
    nA, nB = len(Ax), len(Bx)
    if nA == 0 or nB == 0:
        return np.zeros(0, int), np.zeros(0, int)
    tx = Ax + pu
    ty = Ay + pv
    dx = Bx[None, :] - tx[:, None]
    dy = By[None, :] - ty[:, None]
    D2 = dx * dx + dy * dy
    la = np.log(np.maximum(Az, 0.5))
    lb = np.log(np.maximum(Bz, 0.5))
    ld = la[:, None] - lb[None, :]
    cost = D2 + 0.14 * np.minimum(ld * ld, 4.0)
    cost[D2 > gate * gate] = np.inf

    ia, ib = [], []
    for _ in range(5):
        row = np.argmin(cost, axis=1)
        rowv = cost[np.arange(nA), row]
        col = np.argmin(cost, axis=0)
        mutual = np.where(np.isfinite(rowv) & (col[row] == np.arange(nA)))[0]
        if len(mutual) == 0:
            break
        jj = row[mutual]
        ia.extend(mutual.tolist())
        ib.extend(jj.tolist())
        cost[mutual, :] = np.inf
        cost[:, jj] = np.inf
    if len(ia) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    return np.asarray(ia, int), np.asarray(ib, int)

def _predict(Ax, Ay, Rx, Ry, Ru, Rv, Rq):
    nref = len(Rx)
    n = len(Ax)
    if nref == 0:
        return np.zeros(n), np.zeros(n)
    K = min(8, nref)
    D2 = (Ax[:, None] - Rx[None, :]) ** 2 + (Ay[:, None] - Ry[None, :]) ** 2
    pu = np.zeros(n)
    pv = np.zeros(n)
    for i in range(n):
        d2 = D2[i]
        if K < nref:
            ids = np.argpartition(d2, K - 1)[:K]
        else:
            ids = np.arange(nref)
        uu = Ru[ids]
        vv = Rv[ids]
        dd = d2[ids]
        mu = float(np.median(uu))
        mv = float(np.median(vv))
        keep = (uu - mu) ** 2 + (vv - mv) ** 2 < 1.4 ** 2
        if int(keep.sum()) >= 3:
            ids = ids[keep]
            uu = Ru[ids]
            vv = Rv[ids]
            dd = d2[ids]
        w = Rq[ids] / (dd + 9.0)
        sw = float(w.sum())
        if sw > 1e-12:
            pu[i] = float((w * uu).sum() / sw)
            pv[i] = float((w * vv).sum() / sw)
        else:
            pu[i] = mu
            pv[i] = mv
    return pu, pv

def _wmed(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    tot = float(cw[-1]) if len(cw) else 0.0
    if tot <= 1e-12:
        return float(np.median(x))
    k = int(np.searchsorted(cw, 0.5 * tot))
    k = min(max(k, 0), len(x) - 1)
    return float(x[o[k]])

def _local_fit(xs, ys, us, vs, qs, qx, qy):
    n = len(xs)
    if n < 4:
        return None
    dx = xs - qx
    dy = ys - qy
    r2 = dx * dx + dy * dy
    cand = (8.0, 10.5, 14.0, 18.0, 23.0, 29.0, 36.0, 45.0, 56.0)

    chosen = None
    for s in cand:
        base = qs * np.exp(-r2 / (2.0 * s * s))
        sw = float(base.sum())
        sw2 = float((base * base).sum()) + 1e-20
        neff = sw * sw / sw2
        cnt = int(np.sum(r2 <= (2.0 * s) ** 2))
        if neff >= 13.0 and cnt >= 10 and s <= 32.0:
            chosen = (s, 2, base)
            break
    if chosen is None:
        for s in cand:
            base = qs * np.exp(-r2 / (2.0 * s * s))
            sw = float(base.sum())
            sw2 = float((base * base).sum()) + 1e-20
            neff = sw * sw / sw2
            cnt = int(np.sum(r2 <= (2.0 * s) ** 2))
            if neff >= 6.5 and cnt >= 5:
                chosen = (s, 1, base)
                break
    if chosen is None:
        return None

    s, order, base = chosen
    xr = dx / s
    yr = dy / s
    if order == 1:
        M = np.column_stack((np.ones(n), xr, yr))
    else:
        M = np.column_stack((np.ones(n), xr, yr, xr * xr, xr * yr, yr * yr))
    k = M.shape[1]

    mu = _wmed(us, base)
    mv = _wmed(vs, base)
    rr = np.sqrt((us - mu) ** 2 + (vs - mv) ** 2)
    rob = 1.0 / (1.0 + (rr / 2.5) ** 2)
    bu = bv = None

    for c in (1.4, 0.8, 0.55, 0.40):
        w = base * rob
        sw = float(w.sum())
        if sw <= 1e-12:
            return None
        H = M.T @ (M * w[:, None])
        tr = max(float(np.trace(H)), 1e-12)
        H[np.diag_indices(k)] += 1e-9 * tr + 1e-12
        if order == 2:
            H[3, 3] += 2e-4 * sw
            H[4, 4] += 2e-4 * sw
            H[5, 5] += 2e-4 * sw
        else:
            H[1, 1] += 1e-5 * sw
            H[2, 2] += 1e-5 * sw
        rhs = np.column_stack((M.T @ (w * us), M.T @ (w * vs)))
        try:
            cf = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return None
        bu = cf[:, 0]
        bv = cf[:, 1]
        ru = us - M @ bu
        rv = vs - M @ bv
        rr = np.sqrt(ru * ru + rv * rv)
        rob = 1.0 / (1.0 + (rr / c) ** 2)

    w = base * rob
    sw = float(w.sum())
    if sw <= 1e-12:
        return None
    H = M.T @ (M * w[:, None])
    tr = max(float(np.trace(H)), 1e-12)
    H[np.diag_indices(k)] += 1e-9 * tr + 1e-12
    if order == 2:
        H[3, 3] += 2e-4 * sw
        H[4, 4] += 2e-4 * sw
        H[5, 5] += 2e-4 * sw
    else:
        H[1, 1] += 1e-5 * sw
        H[2, 2] += 1e-5 * sw
    rhs = np.column_stack((M.T @ (w * us), M.T @ (w * vs)))
    try:
        cf = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        return None
    bu = cf[:, 0]
    bv = cf[:, 1]
    if not np.isfinite(bu[0] + bv[0]):
        return None
    return float(bu[0]), float(bv[0])

def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    Ax, Ay, Az, _, _ = _detect(PA)
    Bx, By, Bz, _, _ = _detect(PB)
    if len(Ax) < 4 or len(Bx) < 4:
        return _fallback(PA, PB)

    gx, gy, gu, gv, gq = _coarse_field(PA, PB)
    if len(gx) == 0:
        return _fallback(PA, PB)

    d2 = (Ax[:, None] - gx[None, :]) ** 2 + (Ay[:, None] - gy[None, :]) ** 2
    near = np.argmin(d2, axis=1)
    pu = gu[near].copy()
    pv = gv[near].copy()

    ia, ib = _match(Ax, Ay, Az, Bx, By, Bz, pu, pv, 3.4)
    if len(ia) < 5:
        return _fallback(PA, PB)

    for gate in (2.3, 1.6, 1.25):
        Rx = Ax[ia]
        Ry = Ay[ia]
        Ru = Bx[ib] - Rx
        Rv = By[ib] - Ry
        Rq = np.clip(np.minimum(Az[ia], Bz[ib]) / 3.5, 0.3, 2.0)
        pu, pv = _predict(Ax, Ay, Rx, Ry, Ru, Rv, Rq)
        ja, jb = _match(Ax, Ay, Az, Bx, By, Bz, pu, pv, gate)
        if len(ja) >= max(6, len(ia) // 2):
            ia, ib = ja, jb

    Rx = Ax[ia]
    Ry = Ay[ia]
    U = Bx[ib] - Rx
    V = By[ib] - Ry
    Q = np.clip(np.minimum(Az[ia], Bz[ib]) / 3.5, 0.3, 2.0)
    good = (
        np.isfinite(Rx + Ry + U + V + Q) &
        (np.abs(U) <= 9.5) & (np.abs(V) <= 9.5)
    )
    Rx, Ry, U, V, Q = Rx[good], Ry[good], U[good], V[good], Q[good]
    if len(Rx) < 5:
        return _fallback(PA, PB)

    # Four-point quadrature matching the mean and variance of the central 10x10 pixels.
    ests = []
    for ox in (-DELTA, DELTA):
        for oy in (-DELTA, DELTA):
            r = _local_fit(Rx, Ry, U, V, Q, CX + ox, CY + oy)
            if r is not None:
                ests.append(r)
    if not ests:
        return _fallback(PA, PB)
    arr = np.asarray(ests, float)
    u = float(np.median(arr[:, 0]))
    v = float(np.median(arr[:, 1]))
    if not np.isfinite(u + v):
        return _fallback(PA, PB)
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
