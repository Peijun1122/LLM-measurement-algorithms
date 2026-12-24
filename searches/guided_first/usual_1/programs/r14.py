import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    P = nd.gaussian_filter(D, 0.55) - nd.gaussian_filter(D, 3.20)
    return P - float(np.median(P))


def _hann_window(n, size):
    h = np.hanning(size)
    w = np.zeros((n, n), float)
    k = (n - size) // 2
    w[k:k + size, k:k + size] = np.outer(h, h)
    return w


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


def _peak(C, guess, rad, lim=10):
    n = C.shape[0]
    c = n // 2
    gx, gy = guess
    xlo = max(-lim, int(np.floor(gx)) - rad)
    xhi = min(lim, int(np.ceil(gx)) + rad)
    ylo = max(-lim, int(np.floor(gy)) - rad)
    yhi = min(lim, int(np.ceil(gy)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0.0, 0.0, -1.0, 0.0, 1

    sub = C[c + ylo:c + yhi + 1, c + xlo:c + xhi + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    u = float(xlo + ii)
    v = float(ylo + jj)
    cp = float(sub[jj, ii])

    sq = C[c - lim:c + lim + 1, c - lim:c + lim + 1]
    med = float(np.median(sq))
    mad = 1.4826 * float(np.median(np.abs(sq - med))) + 1e-6
    z = (cp - med) / mad
    if not np.isfinite(z):
        z = 0.0
    return u, v, cp, float(z), int(sub.size)


def _qvertex(vals, h):
    offs = (-h, 0.0, h)
    oy, ox = np.meshgrid(offs, offs, indexing='ij')
    x = ox.ravel()
    y = oy.ravel()
    z = vals.ravel()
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


def _refine(PA, PBsp, n, S, u0, v0):
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    h1 = np.hanning(S)
    w = np.outer(h1, h1)
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    sw = float(w.sum()) + 1e-20
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 1e-18:
        return float(u0), float(v0)

    def corr_at(dx, dy):
        b = nd.map_coordinates(PBsp, [yy + dy, xx + dx], order=3,
                               mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-18:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    u = float(u0)
    v = float(v0)
    for h in (0.50, 0.25):
        cur = corr_at(u, v)
        offs = (-h, 0.0, h)
        vals = np.empty((3, 3), float)
        for iy, oy in enumerate(offs):
            for ix, ox in enumerate(offs):
                if ix == 1 and iy == 1:
                    vals[iy, ix] = cur
                else:
                    vals[iy, ix] = corr_at(u + ox, v + oy)
        du, dv, ok = _qvertex(vals, h)
        if ok:
            un = float(np.clip(u + du, -9.8, 9.8))
            vn = float(np.clip(v + dv, -9.8, 9.8))
            if corr_at(un, vn) > cur + 1e-8:
                u, v = un, vn
    return float(np.clip(u, -9.8, 9.8)), float(np.clip(v, -9.8, 9.8))


def _score_shift(PA, PBsp, n, S, dx, dy):
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    h1 = np.hanning(S)
    w = np.outer(h1, h1)
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    sw = float(w.sum()) + 1e-20
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 1e-18:
        return -2.0
    b = nd.map_coordinates(PBsp, [yy + dy, xx + dx], order=3,
                           mode='nearest', prefilter=False)
    bc = b - float((w * b).sum() / sw)
    vb = float((w * bc * bc).sum())
    if vb <= 1e-18:
        return -2.0
    return float((w * ac * bc).sum() / np.sqrt(va * vb))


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


def _fit_local_flow(x, y, du, dv, qual, c):
    N = len(x)
    if N < 4:
        return None
    tx = (x - c) / 10.0
    ty = (y - c) / 10.0
    inner = int(np.sum((x - c) ** 2 + (y - c) ** 2 <= 16.0 ** 2))

    degree = 2 if (N >= 9 and inner >= 2) else 1
    if degree == 1:
        X = np.column_stack([np.ones(N), tx, ty])
        penv = np.array([0.0, 0.025, 0.025])
    else:
        X = np.column_stack([np.ones(N), tx, ty,
                             tx * tx, tx * ty, ty * ty])
        penv = np.array([0.0, 0.02, 0.02, 0.16, 0.16, 0.16])

    Y = np.column_stack([du, dv])
    rr = (x - c) ** 2 + (y - c) ** 2
    base = np.clip(qual, 0.01, 1.0) * np.exp(-rr / (2.0 * 13.5 ** 2)) + 1e-8
    base = base / (float(base.mean()) + 1e-12)
    ww = base.copy()
    C = np.zeros((X.shape[1], 2), float)

    for _ in range(5):
        sw = float(ww.sum()) + 1e-12
        H = (X * ww[:, None]).T @ X + np.diag(penv * sw + 1e-10)
        try:
            C = np.linalg.solve(H, X.T @ (ww[:, None] * Y))
        except np.linalg.LinAlgError:
            return None
        res = np.hypot(Y[:, 0] - X @ C[:, 0], Y[:, 1] - X @ C[:, 1])
        sc = 1.4826 * float(np.median(res)) + 0.015
        sc = float(np.clip(sc, 0.025, 0.70))
        ww = base / (1.0 + (res / (2.5 * sc)) ** 2)

    res = np.hypot(Y[:, 0] - X @ C[:, 0], Y[:, 1] - X @ C[:, 1])
    medres = float(np.median(res))
    inlier = float(np.mean(res < 0.55))

    up = float(C[0, 0])
    vp = float(C[0, 1])
    if degree == 2:
        # Mean of (x-c)^2 and (y-c)^2 over the requested central 10x10 is 8.25.
        target = 8.25 / 100.0
        up += target * float(C[3, 0] + C[5, 0])
        vp += target * float(C[3, 1] + C[5, 1])
    return (float(np.clip(up, -9.8, 9.8)),
            float(np.clip(vp, -9.8, 9.8)),
            medres, inlier, N, inner)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    PA = _prep(A, G)
    PB = _prep(B, G)
    PBsp = nd.spline_filter(PB, order=3, mode='nearest')

    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)

    scales = (48, 36, 26, 18)
    wins = {S: _hann_window(n, S) for S in scales}
    surfs = {}
    for S in scales:
        surfs[S] = _corr_surface(PA, PB, wins[S], FPB, FPB2)

    def neff(S):
        w = wins[S]
        return float(w.sum() ** 2 / max((w * w).sum(), 1e-22))

    def sc_value(cp, m, S):
        return cp - 1.5 * np.sqrt(2.0 * np.log(max(m, 2))) / np.sqrt(max(neff(S), 1.0))

    u48, v48, cp48, z48, m48 = _peak(surfs[48], (0.0, 0.0), 10)
    best_score = sc_value(cp48, m48, 48)
    best = (48, u48, v48)

    u36, v36, cp36, z36, m36 = _peak(surfs[36], (u48, v48), 4)
    sc36 = sc_value(cp36, m36, 36)
    if sc36 > best_score + 0.004:
        best_score, best = sc36, (36, u36, v36)

    u26, v26, cp26, z26, m26 = _peak(surfs[26], (u36, v36), 3)
    sc26 = sc_value(cp26, m26, 26)
    if sc26 > best_score + 0.004:
        best_score, best = sc26, (26, u26, v26)

    u18, v18, cp18, z18, m18 = _peak(surfs[18], (u26, v26), 2)
    sc18 = sc_value(cp18, m18, 18)
    if (z18 > 5.2 and cp18 > 0.11 and
            np.hypot(u18 - u26, v18 - v26) <= 2.0 and
            sc18 > best_score + 0.014):
        best_score, best = sc18, (18, u18, v18)

    Sbest, ub, vb = best
    u_base, v_base = _refine(PA, PBsp, n, Sbest, ub, vb)
    if not (np.isfinite(u_base) and np.isfinite(v_base)):
        return 0.0, 0.0

    # Standardised maps used only to pick bright particle candidates.
    ma = float(np.median(PA))
    sa = 1.4826 * float(np.median(np.abs(PA - ma))) + 1e-9
    mb = float(np.median(PB))
    sb = 1.4826 * float(np.median(np.abs(PB - mb))) + 1e-9
    PA_n = (PA - ma) / sa
    PB_n = (PB - mb) / sb

    mx = nd.maximum_filter(PA_n, size=3, mode='nearest')
    mask = (PA_n == mx) & (PA_n > 1.10)
    mask[:8, :] = False
    mask[-8:, :] = False
    mask[:, :8] = False
    mask[:, -8:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return float(u_base), float(v_base)

    r2 = (xs - c) ** 2 + (ys - c) ** 2
    keep = r2 < 27.0 ** 2
    ys, xs, r2 = ys[keep], xs[keep], r2[keep]
    if len(ys) == 0:
        return float(u_base), float(v_base)

    amp = PA_n[ys, xs]
    sel = amp * np.exp(-r2 / (2.0 * 19.0 ** 2))
    if len(ys) > 80:
        order = np.argsort(sel)[::-1][:80]
        ys, xs, r2, amp = ys[order], xs[order], r2[order], amp[order]

    T = 7
    hT = 3
    R = 5
    Q = T + 2 * R
    ipred = int(round(u_base))
    jpred = int(round(v_base))
    swv = np.lib.stride_tricks.sliding_window_view

    px, py, pdu, pdv, pwt = [], [], [], [], []
    for xa, ya, rr2, ampa in zip(xs, ys, r2, amp):
        bx0 = xa + ipred - hT - R
        by0 = ya + jpred - hT - R
        if bx0 < 0 or by0 < 0 or bx0 + Q > n or by0 + Q > n:
            continue

        tm = PA_n[ya - hT:ya + hT + 1, xa - hT:xa + hT + 1]
        tm = tm - tm.mean()
        tn = float(np.sqrt((tm * tm).sum()))
        if tn < 0.65:
            continue

        bp = PB_n[by0:by0 + Q, bx0:bx0 + Q]
        win = swv(bp, (T, T))
        wc = win - win.mean(axis=(-2, -1), keepdims=True)
        wn = np.sqrt((wc * wc).sum(axis=(-2, -1)))
        C = (wc * tm).sum(axis=(-2, -1)) / (wn * tn + 1e-9)

        jj, ii = np.unravel_index(np.argmax(C), C.shape)
        if ii == 0 or jj == 0 or ii == 2 * R or jj == 2 * R:
            continue
        cp = float(C[jj, ii])
        if not np.isfinite(cp) or cp < 0.22:
            continue
        med = float(np.median(C))
        mad = 1.4826 * float(np.median(np.abs(C - med))) + 1e-6
        z = (cp - med) / mad
        if z < 2.5:
            continue

        dx, dy = _subpix(C, jj, ii)
        du = float(ipred + (ii - R) + dx)
        dv = float(jpred + (jj - R) + dy)
        if abs(du - u_base) > 5.5 or abs(dv - v_base) > 5.5:
            continue

        q = (cp * cp) * np.clip(z - 1.2, 0.15, 5.0)
        q *= np.sqrt(np.clip(ampa, 0.25, 5.0))
        if not np.isfinite(q) or q <= 0:
            continue
        px.append(float(xa))
        py.append(float(ya))
        pdu.append(du)
        pdv.append(dv)
        pwt.append(float(q))

    if len(pwt) < 4:
        return float(u_base), float(v_base)

    px = np.asarray(px, float)
    py = np.asarray(py, float)
    pdu = np.asarray(pdu, float)
    pdv = np.asarray(pdv, float)
    pwt = np.asarray(pwt, float)

    fit = _fit_local_flow(px, py, pdu, pdv, pwt, c)
    if fit is None:
        return float(u_base), float(v_base)

    up, vp, medres, inlier, nmatch, n_inner = fit

    # Validate the local-fit shift against the wide estimate on apertures
    # close to the requested central 10x10 support.
    sc_base = 0.5 * (_score_shift(PA, PBsp, n, 16, u_base, v_base) +
                     _score_shift(PA, PBsp, n, 20, u_base, v_base))
    sc_pt = 0.5 * (_score_shift(PA, PBsp, n, 16, up, vp) +
                   _score_shift(PA, PBsp, n, 20, up, vp))

    diff = float(np.hypot(up - u_base, vp - v_base))
    clear = (nmatch >= 5 and medres < 0.42 and
             sc_pt > sc_base + 0.0045 and diff < 3.5)
    strong = (nmatch >= 8 and n_inner >= 2 and inlier > 0.55 and
              medres < 0.28 and diff < 2.5)

    if clear:
        u_ans, v_ans = up, vp
    elif strong and sc_pt > sc_base - 0.0015:
        alpha = 0.50
        u_ans = u_base + alpha * (up - u_base)
        v_ans = v_base + alpha * (vp - v_base)
    else:
        u_ans, v_ans = u_base, v_base

    if not (np.isfinite(u_ans) and np.isfinite(v_ans)):
        return 0.0, 0.0
    return (float(np.clip(u_ans, -9.8, 9.8)),
            float(np.clip(v_ans, -9.8, 9.8)))
