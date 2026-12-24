import numpy as np
from scipy import ndimage as nd


def _remove_background(X, G):
    X = np.asarray(X, float)
    G = np.asarray(G, float)
    xm = float(np.median(X))
    gm = float(np.median(G))
    x = (X - xm).ravel()
    g = (G - gm).ravel()

    gg = float(g @ g)
    if gg < 1e-8:
        alpha = 1.0
    else:
        alpha = float(np.clip((g * x).sum() / (gg + 1e-12), 0.2, 3.0))
    beta = 0.0

    for _ in range(3):
        r = x - alpha * g - beta
        mad = float(np.median(np.abs(r - np.median(r))))
        sig = 1.4826 * mad + 1e-6
        w = 1.0 / (1.0 + (r / (2.2 * sig)) ** 2)
        w *= np.where(r > 1.2 * sig,
                      1.0 / (1.0 + (r / (1.6 * sig)) ** 2), 1.0)

        sw = float(w.sum())
        sg = float((w * g).sum())
        sg2 = float((w * g * g).sum())
        sx = float((w * x).sum())
        sgx = float((w * g * x).sum())
        det = sw * sg2 - sg * sg
        scale = abs(sw * sg2) + abs(sg * sg) + 1e-30
        if det > 1e-10 * scale:
            alpha = float(np.clip((sw * sgx - sg * sx) / det, 0.2, 3.0))
            beta = float((sg2 * sx - sg * sgx) / det)

    return X - (xm + alpha * (G - gm) + beta)


def _parabolic(l, m, r):
    den = l - 2.0 * m + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.8, 0.8))
    return 0.0


def _quad_sub(C, j, i):
    Z = C[j - 1:j + 2, i - 1:i + 2].ravel()
    yy, xx = np.mgrid[-1:2, -1:2]
    xx = xx.ravel().astype(float)
    yy = yy.ravel().astype(float)
    B = np.column_stack([np.ones(9), xx, yy, xx * xx, xx * yy, yy * yy])
    sx = sy = 0.0
    try:
        co = np.linalg.lstsq(B, Z, rcond=None)[0]
        b, c, d, e, f = co[1], co[2], co[3], co[4], co[5]
        H = np.array([[2.0 * d, e], [e, 2.0 * f]], float)
        det = float(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0])
        if d < 0.0 and f < 0.0 and det > 1e-14:
            q = np.linalg.solve(H, np.array([-b, -c], float))
            sx, sy = float(q[0]), float(q[1])
        if (not np.isfinite(sx)) or (not np.isfinite(sy)) or abs(sx) > 0.85 or abs(sy) > 0.85:
            sx = _parabolic(C[j, i - 1], C[j, i], C[j, i + 1])
            sy = _parabolic(C[j - 1, i], C[j, i], C[j + 1, i])
    except Exception:
        sx = _parabolic(C[j, i - 1], C[j, i], C[j, i + 1])
        sy = _parabolic(C[j - 1, i], C[j, i], C[j + 1, i])
    return float(np.clip(sx, -0.75, 0.75)), float(np.clip(sy, -0.75, 0.75))


def _peak_shift(C):
    n = C.shape[0]
    c0 = n // 2
    R = 11
    sub = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j, i = c0 - R + jj, c0 - R + ii
    peak = float(C[j, i])
    sx, sy = _quad_sub(C, j, i)
    du = float(i - c0) + sx
    dv = float(j - c0) + sy

    tmp = sub.copy()
    j0, j1 = max(0, jj - 2), min(sub.shape[0], jj + 3)
    i0, i1 = max(0, ii - 2), min(sub.shape[1], ii + 3)
    tmp[j0:j1, i0:i1] = -1e9
    second = float(tmp.max()) if tmp.size else -1e9
    med = float(np.median(C))
    sd = float(np.std(C)) + 1e-12
    quality = max(0.0, (peak - max(second, med)) / sd)
    if jj <= 0 or jj >= 2 * R or ii <= 0 or ii >= 2 * R:
        quality *= 0.05
    return du, dv, quality


def _weighted_median(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    if cw.size == 0 or cw[-1] <= 0.0:
        return float(np.median(v))
    k = int(np.searchsorted(cw, 0.5 * cw[-1]))
    k = min(max(k, 0), len(o) - 1)
    return float(v[o[k]])


def _phase_consensus(a, b):
    n = a.shape[0]
    c = (n - 1) / 2.0
    Yg, Xg = np.mgrid[:n, :n].astype(float)
    R2 = (Xg - c) ** 2 + (Yg - c) ** 2

    fx = np.fft.fftfreq(n)[None, :]
    fy = np.fft.fftfreq(n)[:, None]
    fr = np.sqrt(fx * fx + fy * fy)
    Hband = np.exp(-((fr / 0.42) ** 4))
    Hband *= 1.0 - np.exp(-((fr / 0.018) ** 2))
    Hband[0, 0] = 0.0

    results = []
    for sigma in (8.0, 11.5, 16.0):
        win = np.exp(-R2 / (2.0 * sigma * sigma))
        FA = np.fft.fft2(a * win)
        FB = np.fft.fft2(b * win)
        P = np.conj(FA) * FB
        mag = np.abs(P)
        medmag = float(np.median(mag)) + 1e-12
        Pw = P / ((mag + 1e-3 * medmag) ** 0.55)
        C = np.fft.fftshift(np.fft.ifft2(Pw * Hband).real)
        du, dv, q = _peak_shift(C)
        w = np.sqrt(12.0 / sigma) * (0.25 + min(q, 25.0))
        if np.isfinite(du) and np.isfinite(dv):
            results.append((du, dv, w))

    if not results:
        return 0.0, 0.0
    arr = np.asarray(results, float)
    uu, vv, ww = arr[:, 0], arr[:, 1], arr[:, 2]
    um = _weighted_median(uu, ww)
    vm = _weighted_median(vv, ww)
    dist = np.sqrt((uu - um) ** 2 + (vv - vm) ** 2)
    wf = ww / (1.0 + (dist / 0.75) ** 2)
    sw = float(wf.sum()) + 1e-12
    u = float((wf * uu).sum() / sw)
    v = float((wf * vv).sum() / sw)
    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = um, vm
    return float(np.clip(u, -11.5, 11.5)), float(np.clip(v, -11.5, 11.5))


def _local_shift(a, b, gx, gy, pred_u, pred_v, r, s, sigma):
    n = a.shape[0]
    w = 2 * r + 1
    bu = int(round(pred_u))
    bv = int(round(pred_v))
    bx = gx + bu
    by = gy + bv
    h = r + s

    if gx - r < 0 or gy - r < 0 or gx + r + 1 > n or gy + r + 1 > n:
        return None
    if bx - h < 0 or by - h < 0 or bx + h + 1 > n or by + h + 1 > n:
        return None

    T = np.asarray(a[gy - r:gy + r + 1, gx - r:gx + r + 1], float)
    reg = np.asarray(b[by - h:by + h + 1, bx - h:bx + h + 1], float)

    try:
        views = np.lib.stride_tricks.sliding_window_view(reg, (w, w))
    except Exception:
        return None
    if views.shape[0] != 2 * s + 1 or views.shape[1] != 2 * s + 1:
        return None

    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    q = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    qs = float(q.sum())
    if qs < 1e-12:
        return None

    mA = float((q * T).sum() / qs)
    A0 = T - mA
    varA = float((q * A0 * A0).sum())
    if varA < 1e-12:
        return None
    qA0 = q * A0

    try:
        s1 = np.einsum('ijkl,kl->ij', views, q)
        s2 = np.einsum('ijkl,kl->ij', views * views, q)
        num = np.einsum('ijkl,kl->ij', views, qA0)
    except Exception:
        return None

    varB = s2 - s1 * s1 / qs
    varB = np.maximum(varB, 1e-12)
    corr = num / np.sqrt(varA * varB)
    corr = np.clip(corr, -1.0, 1.0)

    j, i = np.unravel_index(np.argmax(corr), corr.shape)
    if j <= 0 or j >= 2 * s or i <= 0 or i >= 2 * s:
        return None
    peak = float(corr[j, i])
    if not np.isfinite(peak) or peak < 0.16:
        return None

    sx, sy = _quad_sub(corr, j, i)
    dx = float(i - s) + sx
    dy = float(j - s) + sy
    du = float(bu) + dx
    dv = float(bv) + dy

    tmp = corr.copy()
    j0, j1 = max(0, j - 1), min(corr.shape[0], j + 2)
    i0, i1 = max(0, i - 1), min(corr.shape[1], i + 2)
    tmp[j0:j1, i0:i1] = -1e9
    second = float(tmp.max())
    gap = max(0.0, peak - second)
    qual = (max(peak, 1e-3) ** 2) * (0.12 + min(gap, 0.8))

    if not (np.isfinite(du) and np.isfinite(dv) and np.isfinite(qual)):
        return None
    return float(du), float(dv), float(qual), float(peak)


def _fit_model(pos, vec, qual, spatial_sigma, residual_scale):
    pos = np.asarray(pos, float)
    vec = np.asarray(vec, float)
    qual = np.asarray(qual, float)
    if len(pos) < 7:
        return None

    good = (np.isfinite(vec[:, 0]) & np.isfinite(vec[:, 1]) &
            (np.abs(vec[:, 0]) < 11.5) & (np.abs(vec[:, 1]) < 11.5))
    pos, vec, qual = pos[good], vec[good], qual[good]
    if len(pos) < 7:
        return None

    r2 = pos[:, 0] ** 2 + pos[:, 1] ** 2
    base = np.maximum(qual, 1e-8) * np.exp(-r2 / (2.0 * spatial_sigma * spatial_sigma))
    mx = float(base.max()) if base.size else 0.0
    if mx <= 1e-15:
        return None
    base /= mx

    x = pos[:, 0] / 10.0
    y = pos[:, 1] / 10.0
    D = np.column_stack([np.ones(len(pos)), x, y, x * x, x * y, y * y])

    sw0 = max(float(base.sum()), 1e-9)
    pen = np.array([1e-9, 0.003, 0.003, 0.020, 0.020, 0.020], float) * sw0
    W = base.copy()
    P = np.zeros((6, 2), float)

    for _ in range(5):
        H = D.T @ (D * W[:, None]) + np.diag(pen)
        rhs = D.T @ (vec * W[:, None])
        try:
            P = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            P = np.linalg.lstsq(D, vec, rcond=None)[0]
        res = vec - D @ P
        rn = np.sqrt(np.sum(res * res, axis=1))
        W = base / (1.0 + (rn / max(residual_scale, 1e-3)) ** 2)

    H = D.T @ (D * W[:, None]) + np.diag(pen)
    rhs = D.T @ (vec * W[:, None])
    try:
        P = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        P = np.linalg.lstsq(D, vec, rcond=None)[0]

    if not np.all(np.isfinite(P)):
        return None
    res = vec - D @ P
    rn = np.sqrt(np.sum(res * res, axis=1))
    rms = float(np.sqrt((W * rn * rn).sum() / (W.sum() + 1e-12)))
    return P, rms, len(pos)


def _field(P, Xg, Yg, cx, cy):
    x = (Xg - cx) / 10.0
    y = (Yg - cy) / 10.0
    U = (P[0, 0] + P[1, 0] * x + P[2, 0] * y +
         P[3, 0] * x * x + P[4, 0] * x * y + P[5, 0] * y * y)
    V = (P[0, 1] + P[1, 1] * x + P[2, 1] * y +
         P[3, 1] * x * x + P[4, 1] * x * y + P[5, 1] * y * y)
    return np.clip(U, -12.0, 12.0), np.clip(V, -12.0, 12.0)


def _central_zncc(a, b_spl, u, v, cx, cy, sigma):
    lo, hi = 42, 86
    Yg, Xg = np.mgrid[lo:hi, lo:hi].astype(float)
    Ap = a[lo:hi, lo:hi]
    w = np.exp(-(((Xg - cx) ** 2 + (Yg - cy) ** 2) / (2.0 * sigma * sigma)))
    ws = float(w.sum()) + 1e-12
    ma = float((w * Ap).sum() / ws)
    a0 = Ap - ma
    wa = w * a0
    sa = float((w * a0 * a0).sum()) + 1e-20

    try:
        bw = nd.map_coordinates(b_spl, [Yg + v, Xg + u],
                                order=3, prefilter=False, mode='nearest')
    except Exception:
        return -1.0
    mb = float((w * bw).sum() / ws)
    b0 = bw - mb
    sb = float((w * b0 * b0).sum()) + 1e-20
    return float((wa * b0).sum() / np.sqrt(sa * sb + 1e-30))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    cx = cy = (n - 1) / 2.0

    a = _remove_background(A, G)
    b = _remove_background(B, G)
    a -= np.median(a)
    b -= np.median(b)
    a = a - nd.gaussian_filter(a, 8.0)
    b = b - nd.gaussian_filter(b, 8.0)
    a = nd.gaussian_filter(a, 0.55)
    b = nd.gaussian_filter(b, 0.55)

    gu, gv = _phase_consensus(a, b)
    phase = (float(np.clip(gu, -11.5, 11.5)), float(np.clip(gv, -11.5, 11.5)))

    base_c = n // 2

    # Pass 1: local displacements around the global estimate.
    pos1, vec1, q1 = [], [], []
    offsets1 = (-20, -10, 0, 10, 20)
    for oy in offsets1:
        for ox in offsets1:
            gx = base_c + ox
            gy = base_c + oy
            res = _local_shift(a, b, gx, gy, gu, gv, 14, 7, 7.5)
            if res is None:
                continue
            du, dv, wgt, peak = res
            pos1.append((gx - cx, gy - cy))
            vec1.append((du, dv))
            q1.append(wgt)

    fit1 = _fit_model(pos1, vec1, q1, spatial_sigma=26.0, residual_scale=1.15)
    if fit1 is None:
        return phase
    P1, rms1, cnt1 = fit1
    if cnt1 < 8:
        return phase
    if abs(P1[0, 0] - gu) > 7.0 or abs(P1[0, 1] - gv) > 7.0:
        return phase

    Yg, Xg = np.mgrid[:n, :n].astype(float)
    B_spl = nd.spline_filter(b, order=3, mode='nearest')
    U1, V1 = _field(P1, Xg, Yg, cx, cy)

    try:
        B1 = nd.map_coordinates(B_spl, [Yg + V1, Xg + U1],
                                order=3, prefilter=False, mode='nearest')
    except Exception:
        return phase

    # Pass 2: residual field after deformation with the first fit.
    pos2, vec2, q2 = [], [], []
    offsets2 = (-16, -8, 0, 8, 16)
    for oy in offsets2:
        for ox in offsets2:
            gx = base_c + ox
            gy = base_c + oy
            res = _local_shift(a, B1, gx, gy, 0.0, 0.0, 10, 3, 5.4)
            if res is None:
                continue
            du, dv, wgt, peak = res
            pos2.append((gx - cx, gy - cy))
            vec2.append((du, dv))
            q2.append(wgt)

    fit2 = _fit_model(pos2, vec2, q2, spatial_sigma=12.0, residual_scale=0.55)
    if fit2 is not None and fit2[2] >= 6 and fit2[1] < 1.1:
        P2 = fit2[0]
        P = P1 + P2
    else:
        P = P1.copy()

    if not np.all(np.isfinite(P)):
        return phase

    # Warp the original B with the total field once.
    Ut, Vt = _field(P, Xg, Yg, cx, cy)
    try:
        B2 = nd.map_coordinates(B_spl, [Yg + Vt, Xg + Ut],
                                order=3, prefilter=False, mode='nearest')
    except Exception:
        B2 = B1

    # Quadratic mean over the central 10 x 10 pixels.
    mean_u = float(P[0, 0] + (P[3, 0] + P[5, 0]) * 0.0825)
    mean_v = float(P[0, 1] + (P[3, 1] + P[5, 1]) * 0.0825)

    # Direct central residual after deformation, averaged around the centre.
    ru, rv, rw = [], [], []
    for gy in (base_c - 1, base_c):
        for gx in (base_c - 1, base_c):
            res = _local_shift(a, B2, gx, gy, 0.0, 0.0, 9, 2, 5.0)
            if res is None:
                continue
            du, dv, wgt, peak = res
            if abs(du) > 1.3 or abs(dv) > 1.3:
                continue
            conf = min(1.0, max(0.0, (peak - 0.12) / 0.30))
            ww = max(wgt * conf, 1e-9)
            ru.append(du)
            rv.append(dv)
            rw.append(ww)

    if ru:
        wsum = float(sum(rw))
        du_res = float(sum(w * x for w, x in zip(rw, ru)) / wsum)
        dv_res = float(sum(w * x for w, x in zip(rw, rv)) / wsum)
        du_res = float(np.clip(du_res, -0.8, 0.8))
        dv_res = float(np.clip(dv_res, -0.8, 0.8))
        cand_u = mean_u + du_res
        cand_v = mean_v + dv_res
    else:
        cand_u, cand_v = mean_u, mean_v

    if not (np.isfinite(cand_u) and np.isfinite(cand_v)):
        return phase
    cand_u = float(np.clip(cand_u, -11.5, 11.5))
    cand_v = float(np.clip(cand_v, -11.5, 11.5))

    # Accept the field-based estimate only if it is credible in the centre.
    try:
        zc = _central_zncc(a, B_spl, cand_u, cand_v, cx, cy, 7.0)
        zp = _central_zncc(a, B_spl, phase[0], phase[1], cx, cy, 7.0)
        if np.isfinite(zc) and np.isfinite(zp) and zc < zp - 0.025:
            return phase
    except Exception:
        pass

    return cand_u, cand_v
