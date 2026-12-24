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
    alpha = 1.0 if gg < 1e-8 else float(np.clip((g * x).sum() / (gg + 1e-12), 0.2, 3.0))
    beta = 0.0
    for _ in range(3):
        r = x - alpha * g - beta
        mad = float(np.median(np.abs(r - np.median(r))))
        sig = 1.4826 * mad + 1e-6
        w = 1.0 / (1.0 + (r / (2.2 * sig)) ** 2)
        w *= np.where(r > 1.2 * sig, 1.0 / (1.0 + (r / (1.6 * sig)) ** 2), 1.0)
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


def _quadratic_peak(C, j, i):
    yy, xx = np.mgrid[-1:2, -1:2]
    xx = xx.ravel().astype(float)
    yy = yy.ravel().astype(float)
    Z = C[j - 1:j + 2, i - 1:i + 2].ravel()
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
    return float(np.clip(sx, -0.8, 0.8)), float(np.clip(sy, -0.8, 0.8))


def _phase_peak(C):
    n = C.shape[0]
    c0 = n // 2
    R = 11
    sub = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j, i = c0 - R + jj, c0 - R + ii
    peak = float(C[j, i])
    sx, sy = _quadratic_peak(C, j, i)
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
        du, dv, q = _phase_peak(C)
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


def _detect_points(img, cx, cy, rmax, cap):
    n = img.shape[0]
    sm = nd.gaussian_filter(img, 0.35)
    resp = sm - nd.gaussian_filter(img, 1.75)
    med = float(np.median(resp))
    mad = float(np.median(np.abs(resp - med)))
    sig = 1.4826 * mad + 1e-9
    mx = nd.maximum_filter(resp, size=3, mode='nearest')
    ys, xs = np.nonzero((resp == mx) & (resp > med + 1.85 * sig))
    if ys.size == 0:
        return []

    keep = (ys >= 4) & (ys < n - 4) & (xs >= 4) & (xs < n - 4)
    ys, xs = ys[keep], xs[keep]
    if ys.size == 0:
        return []
    rr = (xs - cx) ** 2 + (ys - cy) ** 2
    keep = rr <= rmax * rmax
    ys, xs, rr = ys[keep], xs[keep], rr[keep]
    if ys.size == 0:
        return []

    amp = np.maximum(resp[ys, xs] - med, 1e-9)
    score = amp * np.exp(-rr / (2.0 * 27.0 * 27.0))
    order = np.argsort(score)[::-1]

    out = []
    used = np.zeros(n * n, bool)
    for k in order:
        y, x = int(ys[k]), int(xs[k])
        if used[y * n + x]:
            continue
        used[y * n + x] = True
        patch = np.maximum(resp[y - 1:y + 2, x - 1:x + 2] - med, 0.0)
        sw = float(patch.sum())
        if sw > 1e-12:
            gy, gx = np.mgrid[-1:2, -1:2]
            dx = float(np.clip((patch * gx).sum() / sw, -0.65, 0.65))
            dy = float(np.clip((patch * gy).sum() / sw, -0.65, 0.65))
        else:
            dx = dy = 0.0
        out.append((x, y, x + dx, y + dy, float(amp[k])))
        if len(out) >= cap:
            break
    return out


def _patch_matches(a, b, pts, gu, gv, cx, cy, patch_w):
    n = a.shape[0]
    r = patch_w // 2
    R = 10
    gy, gx = np.mgrid[-R:R + 1, -R:R + 1].astype(float)
    prior_d2 = (gx - gu) ** 2 + (gy - gv) ** 2

    out_pos, out_vec, out_w = [], [], []
    for (ix, iy, px, py, amp) in pts:
        if iy - R - r < 0 or ix - R - r < 0 or iy + R + r + 1 > n or ix + R + r + 1 > n:
            continue
        T = a[iy - r:iy + r + 1, ix - r:ix + r + 1].astype(float)
        T0 = T - T.mean()
        tn = float(np.sqrt((T0 * T0).sum()))
        if tn < 1e-12:
            continue
        Tn = T0 / tn

        reg = b[iy - R - r:iy + R + r + 1, ix - R - r:ix + R + r + 1].astype(float)
        try:
            P = np.lib.stride_tricks.sliding_window_view(reg, (patch_w, patch_w))
        except Exception:
            continue
        if P.shape[0] != 2 * R + 1 or P.shape[1] != 2 * R + 1:
            continue
        Pm = P.mean(axis=(2, 3), keepdims=True)
        Pd = P - Pm
        Pn = np.sqrt(np.einsum('ijkl,ijkl->ij', Pd, Pd)) + 1e-9
        corr = np.einsum('ijkl,kl->ij', Pd, Tn) / Pn
        corr_adj = corr - 0.0012 * prior_d2

        j, i = np.unravel_index(np.argmax(corr_adj), corr_adj.shape)
        if j <= 0 or j >= 2 * R or i <= 0 or i >= 2 * R:
            continue
        peak = float(corr[j, i])
        if peak < 0.14:
            continue

        sx, sy = _quadratic_peak(corr, j, i)
        du = float(i - R) + sx
        dv = float(j - R) + sy
        if abs(du) > 10.2 or abs(dv) > 10.2:
            continue

        tmp = corr.copy()
        j0, j1 = max(0, j - 2), min(corr.shape[0], j + 3)
        i0, i1 = max(0, i - 2), min(corr.shape[1], i + 3)
        tmp[j0:j1, i0:i1] = -1e9
        med = float(np.median(corr))
        second = max(float(tmp.max()), med)
        gap = max(0.0, peak - second)
        wgt = max(peak, 0.02) ** 2 * (0.18 + min(gap, 0.8))
        if not np.isfinite(wgt) or wgt <= 0.0:
            continue

        out_pos.append((px - cx, py - cy))
        out_vec.append((du, dv))
        out_w.append(float(wgt))

    if not out_pos:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    return np.asarray(out_pos, float), np.asarray(out_vec, float), np.asarray(out_w, float)


def _kernel_field(pos, vec, wt):
    if len(pos) < 3:
        return None
    r2 = pos[:, 0] ** 2 + pos[:, 1] ** 2
    good = np.isfinite(vec[:, 0]) & np.isfinite(vec[:, 1]) & (np.abs(vec[:, 0]) <= 10.5) & (np.abs(vec[:, 1]) <= 10.5)
    if np.sum(good) < 3:
        return None
    pos, vec, wt, r2 = pos[good], vec[good], wt[good], r2[good]

    chosen = None
    last = None
    for h in (4.0, 5.5, 7.0, 9.0, 12.0, 16.0, 22.0):
        wk = wt * np.exp(-r2 / (2.0 * h * h))
        sw = float(wk.sum())
        sw2 = float((wk * wk).sum()) + 1e-20
        eff = sw * sw / sw2 if sw > 1e-12 else 0.0
        if sw <= 1e-12:
            continue
        mean = (wk[:, None] * vec).sum(axis=0) / sw
        est = mean.copy()

        D = np.column_stack([np.ones(len(pos)), pos[:, 0] / h, pos[:, 1] / h])
        H = D.T @ (D * wk[:, None])
        H[1, 1] += 0.055 * sw
        H[2, 2] += 0.055 * sw
        rhs = D.T @ (vec * wk[:, None])
        try:
            P = np.linalg.solve(H, rhs)
            if np.all(np.isfinite(P)):
                if h <= 7.0:
                    est = 0.75 * mean + 0.25 * P[0]
                elif h <= 12.0:
                    est = 0.50 * mean + 0.50 * P[0]
                else:
                    est = 0.35 * mean + 0.65 * P[0]
        except Exception:
            pass

        rn = np.sqrt(((vec - mean[None, :]) ** 2).sum(axis=1))
        near = r2 < (1.7 * h) ** 2
        cnt = int(np.sum(near & (wk > 0.02 * max(float(wk.max()), 1e-12))))
        rec = (float(est[0]), float(est[1]), eff, h, cnt)
        last = rec
        if eff >= 2.4 and cnt >= 3:
            chosen = rec
            break

    if chosen is None:
        if last is None or last[2] < 0.7:
            return None
        chosen = last
    return chosen


def _central_zncc(a, bspl, u, v, cx, cy, sigma):
    lo, hi = 36, 92
    Yg, Xg = np.mgrid[lo:hi, lo:hi].astype(float)
    Ap = a[lo:hi, lo:hi]
    w = np.exp(-((Xg - cx) ** 2 + (Yg - cy) ** 2) / (2.0 * sigma * sigma))
    ws = float(w.sum()) + 1e-12
    ma = float((w * Ap).sum() / ws)
    a0 = Ap - ma
    wa = w * a0
    sa = float((w * a0 * a0).sum()) + 1e-20
    bw = nd.map_coordinates(bspl, [Yg + v, Xg + u], order=3, prefilter=False, mode='nearest')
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

    pts = _detect_points(a, cx, cy, 30.0, 90)
    if len(pts) < 4:
        return phase

    patch_w = 5 if len(pts) >= 65 else 7
    pos, vec, wt = _patch_matches(a, b, pts, phase[0], phase[1], cx, cy, patch_w)
    field = _kernel_field(pos, vec, wt)
    if field is None:
        return phase

    uc, vc, eff, h, cnt = field
    if not (np.isfinite(uc) and np.isfinite(vc)):
        return phase
    if abs(uc) > 11.0 or abs(vc) > 11.0:
        return phase

    try:
        bspl = nd.spline_filter(b, order=3, mode='nearest')
        zc = _central_zncc(a, bspl, uc, vc, cx, cy, 7.5)
        zp = _central_zncc(a, bspl, phase[0], phase[1], cx, cy, 7.5)
    except Exception:
        zc = zp = 0.0

    conf = eff / (eff + 1.8)
    if zc + 0.012 < zp:
        alpha = 0.0
    elif zc < zp:
        alpha = conf * max(0.0, 1.0 - (zp - zc) / 0.035)
    else:
        alpha = conf

    u = phase[0] + alpha * (uc - phase[0])
    v = phase[1] + alpha * (vc - phase[1])

    if not (np.isfinite(u) and np.isfinite(v)):
        return phase
    return float(np.clip(u, -11.5, 11.5)), float(np.clip(v, -11.5, 11.5))
