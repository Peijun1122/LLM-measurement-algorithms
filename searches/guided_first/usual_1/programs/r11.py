import numpy as np
from scipy import ndimage as nd


def _window(n, size):
    h = np.hanning(size)
    w = np.zeros((n, n), float)
    k = (n - size) // 2
    w[k:k + size, k:k + size] = np.outer(h, h)
    return w


def _prep(I, G):
    D = I - G
    P = nd.gaussian_filter(D, 0.55) - nd.gaussian_filter(D, 3.20)
    return P - float(np.median(P))


def _corr_surface(PA, PB, w, FPB, FPB2):
    n = PA.shape[0]
    sw = float(w.sum()) + 1e-20
    wa = w * PA
    sa = float(wa.sum())
    sa2 = float((wa * PA).sum()) - sa * sa / sw
    fwa = np.fft.fft2(wa)
    fw = np.fft.fft2(w)
    sab = np.fft.ifft2(np.conj(fwa) * FPB).real
    sb = np.fft.ifft2(np.conj(fw) * FPB).real
    sb2 = np.fft.ifft2(np.conj(fw) * FPB2).real
    num = sab - sa * sb / sw
    va = max(sa2, 1e-12 * max(float((wa * PA).sum()), 1.0))
    vb = np.maximum(sb2 - sb * sb / sw,
                    1e-12 * np.maximum(sb2, 1.0))
    return np.fft.fftshift(num / np.sqrt(va * vb))


def _peak(C, u0=0.0, v0=0.0, rad=10, lim=10):
    n = C.shape[0]
    c = n // 2
    xlo = max(-lim, int(np.floor(u0)) - rad)
    xhi = min(lim, int(np.ceil(u0)) + rad)
    ylo = max(-lim, int(np.floor(v0)) - rad)
    yhi = min(lim, int(np.ceil(v0)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0, 0, -1.0, 1
    sub = C[c + ylo:c + yhi + 1, c + xlo:c + xhi + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    return (xlo + ii, ylo + jj, float(sub[jj, ii]), int(sub.size))


def _subpix(C, j, i):
    n0, n1 = C.shape
    dx = dy = 0.0
    if 0 < i < n1 - 1:
        l, c, r = C[j, i - 1], C[j, i], C[j, i + 1]
        d = l - 2.0 * c + r
        if d < -1e-12:
            dx = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < j < n0 - 1:
        u, c, d = C[j - 1, i], C[j, i], C[j + 1, i]
        q = u - 2.0 * c + d
        if q < -1e-12:
            dy = float(np.clip(0.5 * (u - d) / q, -0.5, 0.5))
    return dx, dy


def _qvertex(vals, h):
    offs = (-h, 0.0, h)
    oy, ox = np.meshgrid(offs, offs, indexing='ij')
    x, y, z = ox.ravel(), oy.ravel(), vals.ravel()
    M = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    try:
        coef, *_ = np.linalg.lstsq(M, z, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0, 0.0, False
    _, cx, cy, cxx, cxy, cyy = coef
    H = np.array([[2.0 * cxx, cxy], [cxy, 2.0 * cyy]], float)
    det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
    if det <= 1e-12 or H[0, 0] >= 0.0 or H[1, 1] >= 0.0:
        return 0.0, 0.0, False
    try:
        sol = np.linalg.solve(H, np.array([-cx, -cy]))
    except np.linalg.LinAlgError:
        return 0.0, 0.0, False
    return (float(np.clip(sol[0], -1.15 * h, 1.15 * h)),
            float(np.clip(sol[1], -1.15 * h, 1.15 * h)), True)


def _base_estimate(PA, PB):
    n = PA.shape[0]
    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)
    wins = {48: _window(n, 48),
            36: _window(n, 36),
            26: _window(n, 26)}
    surfs = {s: _corr_surface(PA, PB, wins[s], FPB, FPB2)
             for s in (48, 36, 26)}

    u48, v48, c48, m48 = _peak(surfs[48])

    def neff(s):
        w = wins[s]
        return float(w.sum() ** 2 / max((w * w).sum(), 1e-20))

    def score(c, m, s):
        return c - 1.5 * np.sqrt(2.0 * np.log(max(m, 2))) / np.sqrt(max(neff(s), 1.0))

    best_score, bu, bv, bs = score(c48, m48, 48), u48, v48, 48
    u36, v36, c36, m36 = _peak(surfs[36], u48, v48, 4)
    sc36 = score(c36, m36, 36)
    if sc36 > best_score + 0.004:
        best_score, bu, bv, bs = sc36, u36, v36, 36
    u26, v26, c26, m26 = _peak(surfs[26], u36, v36, 3)
    sc26 = score(c26, m26, 26)
    if sc26 > best_score + 0.004:
        best_score, bu, bv, bs = sc26, u26, v26, 26

    S = bs
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    w = wins[S][k:k + S, k:k + S]
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    sw = float(w.sum()) + 1e-12
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 0:
        return 0.0, 0.0
    PBsp = nd.spline_filter(PB, order=3, mode='nearest')

    def corr_at(dx, dy):
        b = nd.map_coordinates(PBsp, [yy + dy, xx + dx], order=3,
                               mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-20:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    u, v = float(bu), float(bv)
    for h in (0.5, 0.25):
        cur = corr_at(u, v)
        offs = (-h, 0.0, h)
        vals = np.empty((3, 3), float)
        for iy, oy in enumerate(offs):
            for ix, ox in enumerate(offs):
                vals[iy, ix] = corr_at(u + ox, v + oy)
        du, dv, ok = _qvertex(vals, h)
        if ok:
            un, vn = u + du, v + dv
            if corr_at(un, vn) > cur:
                u, v = un, vn
    return float(np.clip(u, -9.8, 9.8)), float(np.clip(v, -9.8, 9.8))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    PA = _prep(A, G)
    PB = _prep(B, G)
    u_base, v_base = _base_estimate(PA, PB)

    # Robustly normalised maps for particle detection/template matching.
    ma = float(np.median(PA))
    sa = 1.4826 * float(np.median(np.abs(PA - ma))) + 1e-9
    mb = float(np.median(PB))
    sb = 1.4826 * float(np.median(np.abs(PB - mb))) + 1e-9
    PA_n = (PA - ma) / sa
    PB_n = (PB - mb) / sb

    mx = nd.maximum_filter(PA_n, size=3, mode='nearest')
    mask = (PA_n == mx) & (PA_n > 1.25)
    mask[:8, :] = False
    mask[-8:, :] = False
    mask[:, :8] = False
    mask[:, -8:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return u_base, v_base

    r2 = (xs - c) ** 2 + (ys - c) ** 2
    keep = r2 < 25.0 * 25.0
    ys, xs, r2 = ys[keep], xs[keep], r2[keep]
    if len(ys) == 0:
        return u_base, v_base

    amp = PA_n[ys, xs]
    sel = amp * np.exp(-r2 / (2.0 * 20.0 * 20.0))
    if len(ys) > 80:
        order = np.argsort(sel)[::-1][:80]
        ys, xs, r2, amp = ys[order], xs[order], r2[order], amp[order]

    PBsp = nd.spline_filter(PB, order=3, mode='nearest')

    # Per-particle template matching constrained by the correlation prior.
    T = 7
    hT = 3
    R = 5
    Q = T + 2 * R
    ipred = int(round(u_base))
    jpred = int(round(v_base))
    swv = np.lib.stride_tricks.sliding_window_view

    tx, ty, du_l, dv_l, wt_l, cp_l = [], [], [], [], [], []
    for xa, ya, rr2, ampa in zip(xs, ys, r2, amp):
        bx0 = xa + ipred - hT - R
        by0 = ya + jpred - hT - R
        if bx0 < 0 or by0 < 0 or bx0 + Q > n or by0 + Q > n:
            continue
        tm = PA_n[ya - hT:ya + hT + 1, xa - hT:xa + hT + 1]
        tm = tm - tm.mean()
        tn = float(np.sqrt((tm * tm).sum()))
        if tn < 0.8:
            continue
        bp = PB_n[by0:by0 + Q, bx0:bx0 + Q]
        win = swv(bp, (T, T))
        wc = win - win.mean(axis=(-2, -1), keepdims=True)
        wn = np.sqrt((wc * wc).sum(axis=(-2, -1)))
        num = (wc * tm).sum(axis=(-2, -1))
        C = num / (wn * tn + 1e-9)
        jj, ii = np.unravel_index(np.argmax(C), C.shape)
        if ii == 0 or jj == 0 or ii == 2 * R or jj == 2 * R:
            continue
        cp = float(C[jj, ii])
        if not np.isfinite(cp) or cp < 0.20:
            continue
        med = float(np.median(C))
        mad = 1.4826 * float(np.median(np.abs(C - med))) + 1e-6
        z = (cp - med) / mad
        if z < 2.4:
            continue
        dx, dy = _subpix(C, jj, ii)
        du = float(ipred + (ii - R) + dx)
        dv = float(jpred + (jj - R) + dy)
        if abs(du - u_base) > 6.0 or abs(dv - v_base) > 6.0:
            continue
        wgt = ((cp * cp) * np.clip(z - 1.5, 0.15, 7.0)
               * np.sqrt(np.clip(ampa, 0.25, 6.0))
               * np.exp(-rr2 / (2.0 * 15.0 * 15.0)))
        if not np.isfinite(wgt) or wgt <= 0:
            continue
        tx.append((xa - c) / 12.0)
        ty.append((ya - c) / 12.0)
        du_l.append(du)
        dv_l.append(dv)
        wt_l.append(wgt)
        cp_l.append(cp)

    if len(wt_l) < 4:
        return u_base, v_base

    tx = np.asarray(tx, float)
    ty = np.asarray(ty, float)
    du_a = np.asarray(du_l, float)
    dv_a = np.asarray(dv_l, float)
    w0 = np.asarray(wt_l, float)
    cp_a = np.asarray(cp_l, float)
    Xd = np.column_stack([np.ones(len(tx)), tx, ty])

    def fit_linear(w):
        sw = float(w.sum()) + 1e-12
        H = (Xd * w[:, None]).T @ Xd
        H = H + np.diag([1e-8, 0.012, 0.012]) * sw + 1e-9 * np.eye(3)
        try:
            cu = np.linalg.solve(H, Xd.T @ (w * du_a))
            cv = np.linalg.solve(H, Xd.T @ (w * dv_a))
        except np.linalg.LinAlgError:
            return None, None
        return cu, cv

    ww = w0.copy()
    cu = cv = None
    for _ in range(4):
        cu, cv = fit_linear(ww)
        if cu is None:
            break
        ru = du_a - Xd @ cu
        rv = dv_a - Xd @ cv
        res = np.hypot(ru, rv)
        sc = 1.4826 * float(np.median(res)) + 1e-6
        sc = float(np.clip(sc, 0.10, 1.2))
        ww = w0 / (1.0 + (res / (2.5 * sc)) ** 2)

    if cu is None or cv is None or not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
        return u_base, v_base

    u_tr = float(cu[0])
    v_tr = float(cv[0])
    if not (np.isfinite(u_tr) and np.isfinite(v_tr)):
        return u_base, v_base
    res = np.hypot(du_a - Xd @ cu, dv_a - Xd @ cv)
    med_res = float(np.median(res))
    n_inner = int(np.sum((tx * 12.0) ** 2 + (ty * 12.0) ** 2 < 13.0 ** 2))

    # Direct centre-weighted alignment check between base and particle estimate.
    def centre_score(dx, dy, S=18):
        k = (n - S) // 2
        a = PA[k:k + S, k:k + S]
        w = _window(n, S)[k:k + S, k:k + S]
        yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
        sw = float(w.sum()) + 1e-12
        ac = a - float((w * a).sum() / sw)
        va = float((w * ac * ac).sum())
        if va <= 1e-16:
            return -2.0
        b = nd.map_coordinates(PBsp, [yy + dy, xx + dx], order=3,
                               mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-16:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    sc_base = centre_score(u_base, v_base)
    sc_tr = centre_score(u_tr, v_tr)

    diff = float(np.hypot(u_tr - u_base, v_tr - v_base))
    strong = (len(wt_l) >= 6 and n_inner >= 2 and med_res < 0.55
              and sc_tr > sc_base - 0.006)
    supported = (len(wt_l) >= 4 and med_res < 0.85
                 and sc_tr > sc_base + 0.008)

    if diff < 3.8 and np.mean(cp_a) > 0.25 and (strong or supported):
        return (float(np.clip(u_tr, -9.8, 9.8)),
                float(np.clip(v_tr, -9.8, 9.8)))
    return u_base, v_base
