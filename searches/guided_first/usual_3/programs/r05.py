import numpy as np
from scipy import ndimage as nd
from scipy.optimize import linear_sum_assignment


def _phase_fallback(a, b):
    n = a.shape[0]
    lo = (n - 48) // 2
    ca = a[lo:lo + 48, lo:lo + 48].astype(float, copy=True)
    cb = b[lo:lo + 48, lo:lo + 48].astype(float, copy=True)
    ca -= ca.mean()
    cb -= cb.mean()
    w = np.outer(np.hanning(48), np.hanning(48))
    FA = np.fft.fft2(ca * w)
    FB = np.fft.fft2(cb * w)
    F = np.conj(FA) * FB
    C = np.fft.fftshift(np.fft.ifft2(F / (np.abs(F) + 1e-9)).real)
    c0 = 24
    R = 11
    sub = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j, i = c0 - R + jj, c0 - R + ii
    j0, i0 = max(j - 1, 0), max(i - 1, 0)
    P = np.maximum(C[j0:j + 2, i0:i + 2], 0.0)
    yy, xx = np.mgrid[j0:j0 + P.shape[0], i0:i0 + P.shape[1]]
    s = float(P.sum()) + 1e-12
    u = float((P * xx).sum() / s) - c0
    v = float((P * yy).sum() / s) - c0
    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = float(i - c0), float(j - c0)
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))


def _detect(img, cx, cy, rmax, cap):
    n = img.shape[0]
    sm = nd.gaussian_filter(img, 0.8)
    bg = nd.gaussian_filter(img, 2.4)
    resp = sm - bg
    med = float(np.median(resp))
    mad = float(np.median(np.abs(resp - med)))
    sig = 1.4826 * mad + 1e-9
    mx = nd.maximum_filter(resp, size=3, mode='nearest')
    mask = (resp == mx) & (resp > med + 2.7 * sig)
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
    score = amp * np.exp(-rr / (2.0 * (rmax * 0.9) ** 2))
    order = np.argsort(score)[::-1]

    pos = []
    out_amp = []
    taken = np.zeros((n, n), bool)
    for k in order:
        y, x = int(ys[k]), int(xs[k])
        if taken[y, x]:
            continue
        # suppress near-duplicate maxima, leaving room for close particles
        y0, y1 = max(0, y - 2), min(n, y + 3)
        x0, x1 = max(0, x - 2), min(n, x + 3)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        if np.any(taken[y0:y1, x0:x1] & (((xx - x) ** 2 + (yy - y) ** 2) <= 2)):
            continue

        patch = sm[y - 1:y + 2, x - 1:x + 2]
        base = float(patch.min())
        wt = np.maximum(patch - base, 0.0)
        sw = float(wt.sum())
        if sw > 1e-12:
            gy, gx = np.mgrid[-1:2, -1:2]
            dx = float((wt * gx).sum() / sw)
            dy = float((wt * gy).sum() / sw)
        else:
            dx = dy = 0.0
        dx = float(np.clip(dx, -0.75, 0.75))
        dy = float(np.clip(dy, -0.75, 0.75))
        pos.append((x + dx, y + dy))
        out_amp.append(float(amp[k]))
        taken[y, x] = True
        if len(pos) >= cap:
            break

    if not pos:
        return np.empty((0, 2)), np.empty(0)
    return np.asarray(pos, float), np.asarray(out_amp, float)


def _initial_vote(pa, aa, pb, ab, cx, cy):
    if len(pa) == 0 or len(pb) == 0:
        return None
    r2 = (pa[:, 0] - cx) ** 2 + (pa[:, 1] - cy) ** 2
    use = r2 < 28.0 * 28.0
    if np.sum(use) < 2:
        use = np.ones(len(pa), bool)
    P = pa[use]
    Aamp = aa[use]
    wa = np.exp(-r2[use] / (2.0 * 15.0 * 15.0))
    wa /= (np.max(Aamp) + 1e-9)

    du = pb[None, :, 0] - P[:, None, 0]
    dv = pb[None, :, 1] - P[:, None, 1]
    inside = (np.abs(du) <= 10.0) & (np.abs(dv) <= 10.0)
    if not np.any(inside):
        return None

    logr = np.abs(np.log((ab[None, :] + 1e-6) / (Aamp[:, None] + 1e-6)))
    bright = np.exp(-0.5 * (logr / 0.9) ** 2)
    ww = wa[:, None] * bright * inside
    ww /= (np.max(ww) + 1e-12)

    H, xe, ye = np.histogram2d(
        dv[inside], du[inside], bins=40,
        range=[[-10.0, 10.0], [-10.0, 10.0]],
        weights=ww[inside]
    )
    H = nd.gaussian_filter(H, 0.75)
    j, i = np.unravel_index(np.argmax(H), H.shape)
    j0, j1 = max(0, j - 1), min(40, j + 2)
    i0, i1 = max(0, i - 1), min(40, i + 2)
    W = np.maximum(H[j0:j1, i0:i1], 0.0)
    sw = float(W.sum())
    if sw <= 1e-12:
        return None
    yy, xx = np.mgrid[j0:j1, i0:i1]
    # bin centres: -10 + (index + 0.5)*0.5
    u = -10.0 + (float((W * xx).sum() / sw) + 0.5) * 0.5
    v = -10.0 + (float((W * yy).sum() / sw) + 0.5) * 0.5
    return float(u), float(v)


def _fit_field(pa, pb, aa, ab, cx, cy, sigma, ridge):
    if len(pa) < 2:
        return None
    X = pa[:, 0] - cx
    Y = pa[:, 1] - cy
    r2 = X * X + Y * Y
    base = np.exp(-r2 / (2.0 * sigma * sigma))
    base *= 1.0 / (1.0 + 0.15 * np.abs(np.log((ab + 1e-6) / (aa + 1e-6))))
    if base.sum() <= 1e-12:
        return None

    D = pb - pa
    Ad = np.column_stack([np.ones(len(pa)), X / 10.0, Y / 10.0])
    W = base.copy()
    P = np.zeros((3, 2))
    for _ in range(4):
        sw = float(W.sum()) + 1e-12
        H = Ad.T @ (Ad * W[:, None])
        H[0, 0] += 1e-9 * sw
        H[1, 1] += ridge * sw
        H[2, 2] += ridge * sw
        rhs = Ad.T @ (D * W[:, None])
        try:
            P = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            P = np.linalg.lstsq(Ad, D, rcond=None)[0]
        res = np.sqrt(((D - Ad @ P) ** 2).sum(axis=1))
        W = base / (1.0 + (res / 0.85) ** 2)
    return P, Ad, D, base


def _match(pa, pb, aa, ab, pred, gate):
    if len(pa) == 0 or len(pb) == 0:
        return np.empty(0, int), np.empty(0, int), np.empty((0, 2))
    d2 = ((pb[None, :, :] - pred[:, None, :]) ** 2).sum(axis=2)
    dist = np.sqrt(d2 + 1e-12)
    logr = np.abs(np.log((ab[None, :] + 1e-6) / (aa[:, None] + 1e-6)))
    cost = dist + 0.22 * np.minimum(logr, 2.5)
    na, nb = cost.shape
    full = np.hstack([cost, np.full((na, na), gate)])
    ri, ci = linear_sum_assignment(full)
    keep = (ci < nb) & (dist[ri, ci] < gate)
    ri, ci = ri[keep], ci[keep]
    return ri, ci, pb[ci] - pa[ri]


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    cx = cy = (n - 1) / 2.0

    a0 = A - G
    b0 = B - G
    a0 -= np.median(a0)
    b0 -= np.median(b0)
    # Suppress residual broad illumination and retain small bright particles.
    a = a0 - nd.gaussian_filter(a0, 6.0)
    b = b0 - nd.gaussian_filter(b0, 6.0)
    a = nd.gaussian_filter(a, 0.45)
    b = nd.gaussian_filter(b, 0.45)

    cu, cv = _phase_fallback(a, b)

    pa, aa = _detect(a, cx, cy, 35.0, 95)
    pb, ab = _detect(b, cx, cy, 46.0, 165)

    if len(pa) < 4 or len(pb) < 4:
        return cu, cv

    v0 = _initial_vote(pa, aa, pb, ab, cx, cy)
    if v0 is None:
        u0, w0 = cu, cv
    else:
        u0, w0 = v0
    if not (np.isfinite(u0) and np.isfinite(w0)):
        u0, w0 = cu, cv

    P = np.array([[u0, w0], [0.0, 0.0], [0.0, 0.0]], float)
    stages = ((3.2, 15.0, 0.06), (2.4, 12.5, 0.035), (1.85, 10.0, 0.020))
    last = None

    for gate, sigma, ridge in stages:
        X = pa[:, 0] - cx
        Y = pa[:, 1] - cy
        Ad = np.column_stack([np.ones(len(pa)), X / 10.0, Y / 10.0])
        pred = Ad @ P
        ri, ci, dvec = _match(pa, pb, aa, ab, pred, gate)
        if len(ri) < 3:
            return cu, cv
        fit = _fit_field(pa[ri], pb[ci], aa[ri], ab[ci],
                         cx, cy, sigma, ridge)
        if fit is None:
            return cu, cv
        P = fit[0]
        last = (ri, ci, dvec)

    if last is None:
        return cu, cv
    ri, ci, dvec = last
    if len(ri) < 3:
        return cu, cv

    pam = pa[ri]
    X = pam[:, 0] - cx
    Y = pam[:, 1] - cy
    r2 = X * X + Y * Y
    Ad = np.column_stack([np.ones(len(pam)), X / 10.0, Y / 10.0])
    pred = Ad @ P
    resid = dvec - pred

    # Narrowly centre-weighted robust residual correction for curvature/local shear.
    base = np.exp(-r2 / (2.0 * 9.0 * 9.0))
    base *= 1.0 / (1.0 + 0.15 * np.abs(np.log((ab[ci] + 1e-6) / (aa[ri] + 1e-6))))
    rn = np.sqrt((resid * resid).sum(axis=1))
    wfin = base / (1.0 + (rn / 0.9) ** 2)
    sw = float(wfin.sum()) + 1e-12
    corr_r = (wfin[:, None] * resid).sum(axis=0) / sw
    u = float(P[0, 0] + corr_r[0])
    v = float(P[0, 1] + corr_r[1])

    # Confidence of the trajectory solution near the target point.
    near = r2 < 22.0 * 22.0
    cnt = int(np.sum(near))
    central_all = int(np.sum(((pa[:, 0] - cx) ** 2 + (pa[:, 1] - cy) ** 2) < 19.0 ** 2))
    frac = cnt / max(central_all, 1)
    med_res = float(np.median(rn[near])) if cnt > 0 else 10.0
    eff = (sw * sw) / (float((wfin * wfin).sum()) + 1e-12)

    confident = (cnt >= 4 and frac >= 0.32 and med_res < 1.05 and
                 eff >= 2.5 and np.isfinite(u) and np.isfinite(v) and
                 abs(u) < 11.0 and abs(v) < 11.0)

    if confident:
        return u, v
    return float(cu), float(cv)
