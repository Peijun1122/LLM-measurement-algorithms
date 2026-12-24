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


def _scale_data(PA, PB, w, FPB, FPB2):
    n = PA.shape[0]
    sw = float(w.sum()) + 1e-20
    wa = w * PA
    sa = float(wa.sum())
    sa2 = float((wa * PA).sum()) - sa * sa / sw

    fwa = np.fft.fft2(wa)
    fw = np.fft.fft2(w)

    Fnum = np.conj(fwa) * FPB
    Fsb = np.conj(fw) * FPB
    Fsb2 = np.conj(fw) * FPB2

    sab = np.fft.ifft2(Fnum).real
    sb = np.fft.ifft2(Fsb).real
    sb2 = np.fft.ifft2(Fsb2).real

    va = max(sa2, 1e-12 * max(float((wa * PA).sum()), 1.0))
    vbraw = sb2 - sb * sb / sw
    vb = np.maximum(vbraw, 1e-12 * np.maximum(sb2, 1.0))

    C = np.fft.fftshift((sab - sa * sb / sw) / np.sqrt(va * vb))
    data = {'Fnum': Fnum, 'Fsb': Fsb, 'Fsb2': Fsb2,
            'sa': sa, 'sw': sw, 'va': va}
    return C, data


def _peak(C, guess, rad, lim=10):
    n = C.shape[0]
    c = n // 2
    gx, gy = guess
    xlo = max(-lim, int(np.floor(gx)) - rad)
    xhi = min(lim, int(np.ceil(gx)) + rad)
    ylo = max(-lim, int(np.floor(gy)) - rad)
    yhi = min(lim, int(np.ceil(gy)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0.0, 0.0, -1.0, 1

    sub = C[c + ylo:c + yhi + 1, c + xlo:c + xhi + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    return (float(xlo + ii), float(ylo + jj),
            float(sub[jj, ii]), int(sub.size))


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


def _eval_fft(F, u, v, k, n):
    ey = np.exp((2j * np.pi / n) * k * v)
    ex = np.exp((2j * np.pi / n) * k * u)
    return float((ey @ F @ ex).real / (n * n))


def _corr_exact(data, u, v, k, n):
    sab = _eval_fft(data['Fnum'], u, v, k, n)
    sb = _eval_fft(data['Fsb'], u, v, k, n)
    sb2 = _eval_fft(data['Fsb2'], u, v, k, n)
    sw = data['sw']
    num = sab - data['sa'] * sb / sw
    vbraw = sb2 - sb * sb / sw
    vb = max(vbraw, 1e-12 * max(sb2, 1.0))
    if not np.isfinite(vb) or vb <= 0.0:
        return -2.0
    return float(num / np.sqrt(data['va'] * vb))


def _refine_exact(data, n, u0, v0):
    k = np.fft.fftfreq(n) * n
    u = float(np.clip(u0, -9.8, 9.8))
    v = float(np.clip(v0, -9.8, 9.8))
    for h in (0.50, 0.25):
        cur = _corr_exact(data, u, v, k, n)
        offs = (-h, 0.0, h)
        vals = np.empty((3, 3), float)
        for iy, oy in enumerate(offs):
            for ix, ox in enumerate(offs):
                if ix == 1 and iy == 1:
                    vals[iy, ix] = cur
                else:
                    vals[iy, ix] = _corr_exact(data, u + ox, v + oy, k, n)
        du, dv, ok = _qvertex(vals, h)
        if ok:
            un = float(np.clip(u + du, -9.8, 9.8))
            vn = float(np.clip(v + dv, -9.8, 9.8))
            if _corr_exact(data, un, vn, k, n) > cur + 1e-10:
                u, v = un, vn
    return float(np.clip(u, -9.8, 9.8)), float(np.clip(v, -9.8, 9.8))


def _subpix_grid(S, j, i):
    dx = dy = 0.0
    if 0 < i < S.shape[1] - 1:
        l, c, r = S[j, i - 1], S[j, i], S[j, i + 1]
        d = l - 2.0 * c + r
        if d < -1e-12:
            dx = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < j < S.shape[0] - 1:
        a, c, b = S[j - 1, i], S[j, i], S[j + 1, i]
        d = a - 2.0 * c + b
        if d < -1e-12:
            dy = float(np.clip(0.5 * (a - b) / d, -0.5, 0.5))
    return dx, dy


def _particle_estimate(PA, PB, u0, v0, n):
    c = (n - 1) / 2.0
    med0 = float(np.median(PA))
    sig = 1.4826 * float(np.median(np.abs(PA - med0))) + 1e-12
    Z = (PA - med0) / sig
    mx = nd.maximum_filter(Z, size=3, mode='nearest')
    mask = (Z >= mx - 1e-12) & (Z > 2.2)
    pts = np.argwhere(mask)
    if len(pts) == 0:
        return None

    yy = pts[:, 0].astype(float)
    xx = pts[:, 1].astype(float)
    dist = np.hypot(xx - c, yy - c)
    keep = dist <= 24.0
    pts = pts[keep]
    dist = dist[keep]
    if len(pts) == 0:
        return None
    order = np.argsort(dist)
    pts = pts[order[:30]]

    half = 3
    R = 4
    size = 2 * R + 1
    win = 2 * half + 1
    total = size + 2 * half

    ix0 = int(round(float(u0)))
    iy0 = int(round(float(v0)))
    matched = []

    for py, px in pts:
        py = int(py)
        px = int(px)
        if py - half < 0 or px - half < 0 or py + half + 1 > n or px + half + 1 > n:
            continue
        T = PA[py - half:py + half + 1, px - half:px + half + 1]
        T = T - float(T.mean())
        nt = float(np.sqrt((T * T).sum())) + 1e-12
        if nt < 1e-9:
            continue

        ys = py + iy0 - R - half
        xs = px + ix0 - R - half
        if ys < 0 or xs < 0 or ys + total > n or xs + total > n:
            continue
        reg = PB[ys:ys + total, xs:xs + total]
        V = np.lib.stride_tricks.sliding_window_view(reg, (win, win))
        Q = V.reshape(size, size, win * win)
        Qc = Q - Q.mean(axis=2, keepdims=True)
        nq = np.sqrt((Qc * Qc).sum(axis=2)) + 1e-12
        dots = (Qc * T.ravel()).sum(axis=2)
        S = dots / (nt * nq)

        jj, ii = np.unravel_index(np.argmax(S), S.shape)
        best = float(S[jj, ii])
        if jj == 0 or jj == size - 1 or ii == 0 or ii == size - 1:
            continue

        mask2 = np.ones_like(S, bool)
        mask2[max(0, jj - 1):min(size, jj + 2),
              max(0, ii - 1):min(size, ii + 2)] = False
        second = float(S[mask2].max()) if np.any(mask2) else -1.0
        med = float(np.median(S))
        mad = 1.4826 * float(np.median(np.abs(S - med))) + 1e-6
        zscore = (best - med) / mad

        if (best < 0.40 or zscore < 4.2 or
                best - second < 0.045):
            continue

        fx, fy = _subpix_grid(S, jj, ii)
        dx = (ii - R) + fx
        dy = (jj - R) + fy
        uu = ix0 + dx
        vv = iy0 + dy
        ww = (best * best) * float(np.clip(zscore - 3.0, 0.35, 2.5))
        matched.append((float(px), float(py), float(uu), float(vv), float(ww)))

    if len(matched) < 6:
        return None

    arr = np.array(matched, float)
    px = arr[:, 0]
    py = arr[:, 1]
    du = arr[:, 2]
    dv = arr[:, 3]
    wm = np.maximum(arr[:, 4], 1e-6)
    r2 = (px - c) ** 2 + (py - c) ** 2
    near15 = int(np.sum(r2 <= 15.0 ** 2))
    if near15 < 2:
        return None
    near12 = int(np.sum(r2 <= 12.0 ** 2))
    hb = 10.0 if near12 >= 7 else (13.5 if near12 >= 3 else 16.5)
    spatial = np.exp(-r2 / (2.0 * hb * hb))
    basew = wm * spatial
    if basew.sum() <= 1e-12:
        return None

    D = 10.0
    tx = (px - c) / D
    ty = (py - c) / D
    N = len(px)
    if N >= 8:
        X = np.column_stack([np.ones(N), tx, ty,
                             tx * tx, tx * ty, ty * ty])
        quad = True
        penvec = np.array([0.0, 0.0, 0.0, 0.18, 0.09, 0.18])
    else:
        X = np.column_stack([np.ones(N), tx, ty])
        quad = False
        penvec = np.zeros(3)
    Y = np.column_stack([du, dv])
    ww = basew.copy()
    C = None
    for _ in range(5):
        sw = float(ww.sum()) + 1e-12
        H = (X * ww[:, None]).T @ X + np.diag(penvec * sw + 1e-10)
        try:
            C = np.linalg.solve(H, X.T @ (ww[:, None] * Y))
        except np.linalg.LinAlgError:
            return None
        pred = X @ C
        res = np.hypot(Y[:, 0] - pred[:, 0], Y[:, 1] - pred[:, 1])
        sc = 1.4826 * float(np.median(res)) + 0.03
        sc = float(np.clip(sc, 0.04, 0.55))
        ww = basew / (1.0 + (res / (2.2 * sc)) ** 2)

    if C is None or not np.all(np.isfinite(C)):
        return None
    pred = X @ C
    res = np.hypot(Y[:, 0] - pred[:, 0], Y[:, 1] - pred[:, 1])
    med_res = float(np.median(res))
    sc = 1.4826 * med_res + 0.03
    sc = float(np.clip(sc, 0.04, 0.55))
    inlier = float(np.mean(res < max(0.28, 2.8 * sc)))
    sw = float(ww.sum()) + 1e-12
    eff = sw * sw / (float((ww * ww).sum()) + 1e-12)

    if eff < 4.0 or med_res > 0.24 or sc > 0.32 or inlier < 0.72:
        return None

    cxw = float((basew * (px - c)).sum() / (basew.sum() + 1e-12))
    cyw = float((basew * (py - c)).sum() / (basew.sum() + 1e-12))
    if np.hypot(cxw, cyw) > 7.0:
        return None

    if quad:
        cc = 8.25 / (D * D)
        cu = float(C[0, 0] + cc * (C[3, 0] + C[5, 0]))
        cv = float(C[0, 1] + cc * (C[3, 1] + C[5, 1]))
    else:
        cu = float(C[0, 0])
        cv = float(C[0, 1])

    if not (np.isfinite(cu) and np.isfinite(cv)):
        return None
    if abs(cu) > 9.8 or abs(cv) > 9.8:
        return None
    if np.hypot(cu - u0, cv - v0) > 4.5:
        return None
    return cu, cv


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    PA = _prep(A, G)
    PB = _prep(B, G)

    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)

    scales = (48, 36, 26)
    wins = {S: _hann_window(n, S) for S in scales}
    surfs = {}
    datas = {}
    for S in scales:
        C, data = _scale_data(PA, PB, wins[S], FPB, FPB2)
        surfs[S] = C
        datas[S] = data

    def neff(S):
        w = wins[S]
        return float(w.sum() ** 2 / max((w * w).sum(), 1e-22))

    def score(cp, m, S):
        return cp - 1.5 * np.sqrt(2.0 * np.log(max(m, 2))) / np.sqrt(
            max(neff(S), 1.0))

    u48, v48, c48, m48 = _peak(surfs[48], (0.0, 0.0), 10)
    best_score = score(c48, m48, 48)
    best = (48, u48, v48)

    u36, v36, c36, m36 = _peak(surfs[36], (u48, v48), 4)
    sc36 = score(c36, m36, 36)
    if sc36 > best_score + 0.004:
        best_score, best = sc36, (36, u36, v36)

    u26, v26, c26, m26 = _peak(surfs[26], (u36, v36), 3)
    sc26 = score(c26, m26, 26)
    if sc26 > best_score + 0.004:
        best_score, best = sc26, (26, u26, v26)

    Sbest, ub, vb = best
    u_base, v_base = _refine_exact(datas[Sbest], n, ub, vb)
    if not (np.isfinite(u_base) and np.isfinite(v_base)):
        return 0.0, 0.0

    try:
        pe = _particle_estimate(PA, PB, u_base, v_base, n)
    except Exception:
        pe = None

    if pe is not None:
        cu, cv = pe
        w18 = _hann_window(n, 18)
        _, d18 = _scale_data(PA, PB, w18, FPB, FPB2)
        k = np.fft.fftfreq(n) * n
        sb0 = _corr_exact(d18, u_base, v_base, k, n)
        sc1 = _corr_exact(d18, cu, cv, k, n)
        margin = sc1 - sb0
        if np.isfinite(margin) and margin > 0.004:
            alpha = float(np.clip(0.40 + 45.0 * margin, 0.0, 1.0))
            u_base = u_base + alpha * (cu - u_base)
            v_base = v_base + alpha * (cv - v_base)

    if not (np.isfinite(u_base) and np.isfinite(v_base)):
        return 0.0, 0.0
    return (float(np.clip(u_base, -9.8, 9.8)),
            float(np.clip(v_base, -9.8, 9.8)))
