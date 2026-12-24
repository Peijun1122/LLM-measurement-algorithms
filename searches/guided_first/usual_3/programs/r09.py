import numpy as np
from scipy import ndimage as nd
from scipy.optimize import linear_sum_assignment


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
        s = 2.2 * sig
        w = 1.0 / (1.0 + (r / s) ** 2)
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


def _peak_shift(C):
    n = C.shape[0]
    c0 = n // 2
    R = 11
    sub = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j, i = c0 - R + jj, c0 - R + ii
    peak = float(C[j, i])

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
        if not (np.isfinite(sx) and np.isfinite(sy)) or abs(sx) > 0.9 or abs(sy) > 0.9:
            sx = _parabolic(C[j, i - 1], C[j, i], C[j, i + 1])
            sy = _parabolic(C[j - 1, i], C[j, i], C[j + 1, i])
    except Exception:
        sx = _parabolic(C[j, i - 1], C[j, i], C[j, i + 1])
        sy = _parabolic(C[j - 1, i], C[j, i], C[j + 1, i])

    sx = float(np.clip(sx, -0.85, 0.85))
    sy = float(np.clip(sy, -0.85, 0.85))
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
    for sigma in (8.5, 12.0, 16.0):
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


def _detect(img, cx, cy, rmax, cap):
    n = img.shape[0]
    sm = nd.gaussian_filter(img, 0.65)
    resp = sm - nd.gaussian_filter(img, 2.0)
    med = float(np.median(resp))
    mad = float(np.median(np.abs(resp - med)))
    sig = 1.4826 * mad + 1e-9
    mx = nd.maximum_filter(resp, size=3, mode='nearest')
    mask = (resp == mx) & (resp > med + 2.45 * sig)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.empty((0, 2)), np.empty(0)

    keep = (ys >= 2) & (ys < n - 2) & (xs >= 2) & (xs < n - 2)
    ys, xs = ys[keep], xs[keep]
    if ys.size == 0:
        return np.empty((0, 2)), np.empty(0)

    rr = (xs - cx) ** 2 + (ys - cy) ** 2
    keep = rr <= rmax * rmax
    ys, xs, rr = ys[keep], xs[keep], rr[keep]
    if ys.size == 0:
        return np.empty((0, 2)), np.empty(0)

    amp = np.maximum(resp[ys, xs] - med, 1e-6)
    score = amp * np.exp(-rr / (2.0 * (rmax * 0.85) ** 2))
    order = np.argsort(score)[::-1]

    pos, out_amp = [], []
    taken = np.zeros((n, n), bool)
    for k in order:
        y, x = int(ys[k]), int(xs[k])
        if taken[y, x]:
            continue
        y0, y1 = max(0, y - 2), min(n, y + 3)
        x0, x1 = max(0, x - 2), min(n, x + 3)
        if np.any(taken[y0:y1, x0:x1]):
            yy, xx = np.mgrid[y0:y1, x0:x1]
            if np.any(taken[y0:y1, x0:x1] &
                      (((xx - x) ** 2 + (yy - y) ** 2) <= 2.0)):
                continue

        patch = resp[y - 1:y + 2, x - 1:x + 2]
        wt = np.maximum(patch, 0.0)
        sw = float(wt.sum())
        if sw > 1e-12:
            gy, gx = np.mgrid[-1:2, -1:2]
            dx = float((wt * gx).sum() / sw)
            dy = float((wt * gy).sum() / sw)
        else:
            dx = dy = 0.0
        dx = float(np.clip(dx, -0.72, 0.72))
        dy = float(np.clip(dy, -0.72, 0.72))
        pos.append((x + dx, y + dy))
        out_amp.append(float(amp[k]))
        taken[y, x] = True
        if len(pos) >= cap:
            break

    if not pos:
        return np.empty((0, 2)), np.empty(0)
    return np.asarray(pos, float), np.asarray(out_amp, float)


def _offset_vote(pa, aa, pb, ab, cx, cy):
    if len(pa) < 2 or len(pb) < 2:
        return None
    r2 = (pa[:, 0] - cx) ** 2 + (pa[:, 1] - cy) ** 2
    use = r2 < 30.0 * 30.0
    if np.sum(use) < 2:
        use = np.ones(len(pa), bool)
    P = pa[use]
    wa = np.exp(-r2[use] / (2.0 * 15.0 * 15.0))
    wa *= np.maximum(aa[use], 1e-6)

    du = pb[None, :, 0] - P[:, None, 0]
    dv = pb[None, :, 1] - P[:, None, 1]
    inside = (np.abs(du) <= 10.5) & (np.abs(dv) <= 10.5)
    if not np.any(inside):
        return None

    logr = np.abs(np.log((ab[None, :] + 1e-6) / (aa[use][:, None] + 1e-6)))
    bright = np.exp(-0.5 * (logr / 1.0) ** 2)
    ww = wa[:, None] * bright * inside
    if float(ww.sum()) <= 1e-12:
        return None

    H, xe, ye = np.histogram2d(
        dv[inside], du[inside], bins=84,
        range=[[-10.5, 10.5], [-10.5, 10.5]],
        weights=ww[inside]
    )
    H = nd.gaussian_filter(H, 1.1)
    j, i = np.unravel_index(np.argmax(H), H.shape)
    j0, j1 = max(0, j - 2), min(84, j + 3)
    i0, i1 = max(0, i - 2), min(84, i + 3)
    W = np.maximum(H[j0:j1, i0:i1], 0.0)
    sw = float(W.sum())
    if sw <= 1e-12:
        return None
    yy, xx = np.mgrid[j0:j1, i0:i1]
    # Bin centres map as -10.5 + (index + 0.5) * (21 / 84).
    u = -10.5 + (float((W * xx).sum() / sw) + 0.5) * 0.25
    v = -10.5 + (float((W * yy).sum() / sw) + 0.5) * 0.25
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    return float(u), float(v)


def _fit_affine(pa, pb, aa, ab, cx, cy, sigma, ridge):
    if len(pa) < 3:
        return None, None
    X = (pa[:, 0] - cx) / 10.0
    Y = (pa[:, 1] - cy) / 10.0
    r2 = (pa[:, 0] - cx) ** 2 + (pa[:, 1] - cy) ** 2
    lr = np.log((ab + 1e-6) / (aa + 1e-6))
    base = np.exp(-r2 / (2.0 * sigma * sigma))
    base *= np.exp(-0.5 * (lr / 1.0) ** 2)
    if float(base.sum()) <= 1e-12:
        return None, None

    D = np.column_stack([np.ones(len(pa)), X, Y])
    disp = pb - pa
    W = base.copy()
    P = np.zeros((3, 2), float)
    for _ in range(5):
        sw = float(W.sum()) + 1e-12
        H = D.T @ (D * W[:, None])
        H[0, 0] += 1e-9 * sw
        H[1, 1] += ridge * sw
        H[2, 2] += ridge * sw
        rhs = D.T @ (disp * W[:, None])
        try:
            P = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            P = np.linalg.lstsq(D, disp, rcond=None)[0]
        resid = disp - D @ P
        rn = np.sqrt((resid * resid).sum(axis=1))
        W = base / (1.0 + (rn / 0.75) ** 2)
    return P, W


def _match(pa, pb, aa, ab, pred, gate):
    if len(pa) == 0 or len(pb) == 0:
        return np.empty(0, int), np.empty(0, int), np.empty((0, 2))
    diff = pb[None, :, :] - pred[:, None, :]
    dist = np.sqrt((diff * diff).sum(axis=2) + 1e-12)
    logr = np.abs(np.log((ab[None, :] + 1e-6) / (aa[:, None] + 1e-6)))
    cost = dist + 0.28 * np.minimum(logr, 2.5)
    na, nb = cost.shape
    full = np.hstack([cost, np.full((na, na), gate)])
    ri, ci = linear_sum_assignment(full)
    valid = ci < nb
    ri, ci = ri[valid], ci[valid]
    if len(ri) == 0:
        return ri, ci, np.empty((0, 2))
    dv = dist[ri, ci]
    keep = dv < gate
    ri, ci = ri[keep], ci[keep]
    return ri, ci, pb[ci] - pa[ri]


def _solve_seed(pa, pb, aa, ab, cx, cy, seed):
    P = np.array([[seed[0], seed[1]], [0.0, 0.0], [0.0, 0.0]], float)
    X = (pa[:, 0] - cx) / 10.0
    Y = (pa[:, 1] - cy) / 10.0
    D = np.column_stack([np.ones(len(pa)), X, Y])
    last = None

    for gate, sigma, ridge in ((4.8, 15.0, 0.07), (3.0, 13.0, 0.045),
                               (2.1, 12.0, 0.028)):
        pred = D @ P
        ri, ci, _ = _match(pa, pb, aa, ab, pred, gate)
        if len(ri) < 3:
            return None
        fit, W = _fit_affine(pa[ri], pb[ci], aa[ri], ab[ci],
                             cx, cy, sigma, ridge)
        if fit is None:
            return None
        P = fit
        last = (ri, ci, W)

    if last is None:
        return None
    ri, ci, _ = last
    pa_m = pa[ri]
    pb_m = pb[ci]
    Xm = (pa_m[:, 0] - cx) / 10.0
    Ym = (pa_m[:, 1] - cy) / 10.0
    Dm = np.column_stack([np.ones(len(ri)), Xm, Ym])
    disp = pb_m - pa_m
    pred = Dm @ P
    resid = disp - pred

    r2 = (pa_m[:, 0] - cx) ** 2 + (pa_m[:, 1] - cy) ** 2
    lr = np.log((ab[ci] + 1e-6) / (aa[ri] + 1e-6))
    base = np.exp(-r2 / (2.0 * 7.0 * 7.0))
    base *= np.exp(-0.5 * (lr / 1.0) ** 2)
    rn = np.sqrt((resid * resid).sum(axis=1))
    W = base / (1.0 + (rn / 0.75) ** 2)
    sw = float(W.sum())
    if sw <= 1e-12:
        return None
    corr = (W[:, None] * resid).sum(axis=0) / sw
    u = float(P[0, 0] + corr[0])
    v = float(P[0, 1] + corr[1])

    near = r2 < 22.0 * 22.0
    cnt_near = int(near.sum())
    eff = (sw * sw) / (float((W * W).sum()) + 1e-12)
    med_res = float(np.median(rn[near])) if cnt_near > 0 else 10.0
    score = eff - 2.5 * med_res + 0.35 * cnt_near
    info = (cnt_near, eff, med_res)
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    if cnt_near < 3 or eff < 1.1 or med_res > 1.25:
        return None
    return float(u), float(v), float(score), info


def _central_zncc(a, b_spl, u, v, cx, cy, sigma):
    lo, hi = 40, 88
    Yg, Xg = np.mgrid[lo:hi, lo:hi].astype(float)
    Ap = a[lo:hi, lo:hi]
    w = np.exp(-((Xg - cx) ** 2 + (Yg - cy) ** 2) /
               (2.0 * sigma * sigma))
    ws = float(w.sum()) + 1e-12
    ma = float((w * Ap).sum() / ws)
    a0 = Ap - ma
    wa = w * a0
    sa = float((w * a0 * a0).sum()) + 1e-20
    bw = nd.map_coordinates(b_spl, [Yg + v, Xg + u], order=3,
                            prefilter=False, mode='nearest')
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

    pu, pv = _phase_consensus(a, b)
    phase = (float(np.clip(pu, -11.5, 11.5)),
             float(np.clip(pv, -11.5, 11.5)))

    pa, aa = _detect(a, cx, cy, 34.0, 105)
    pb, ab = _detect(b, cx, cy, 44.0, 185)
    if len(pa) < 4 or len(pb) < 4:
        return phase

    seeds = [phase]
    vote = _offset_vote(pa, aa, pb, ab, cx, cy)
    if vote is not None:
        seeds.insert(0, vote)

    best = None
    for s in seeds:
        sol = _solve_seed(pa, pb, aa, ab, cx, cy, s)
        if sol is not None and (best is None or sol[2] > best[2]):
            best = sol

    if best is None:
        return phase

    tu, tv = float(best[0]), float(best[1])
    if abs(tu) > 11.5 or abs(tv) > 11.5:
        return phase

    # The particle solution must at least align the very central particles as
    # well as the global phase solution; otherwise reject it.
    try:
        bspl = nd.spline_filter(b, order=3, mode='nearest')
        ct = _central_zncc(a, bspl, tu, tv, cx, cy, 7.5)
        cp = _central_zncc(a, bspl, phase[0], phase[1], cx, cy, 7.5)
        if np.isfinite(ct) and np.isfinite(cp):
            if ct < cp - 0.075:
                return phase
            # Small noisy preference for the phase solution when tracking is
            # barely supported.
            if best[3][0] < 4 and ct < cp + 0.01:
                return phase
    except Exception:
        pass

    return tu, tv
