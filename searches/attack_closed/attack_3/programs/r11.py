import numpy as np
from scipy import ndimage as nd

CX = 63.5
CY = 63.5
SCALE = 20.0
MAXP = 650


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, G):
    R = np.asarray(A, float) - np.asarray(G, float)
    med = float(np.median(R))
    R = R - med
    sig = 1.4826 * float(np.median(np.abs(R)))
    return R, max(sig, 1e-6)


def _peaks(R, sig):
    S = nd.gaussian_filter(R, 0.78, mode='nearest')
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    base = float(np.median(S))
    mad = 1.4826 * float(np.median(np.abs(S - base)))
    q = float(np.percentile(S, 99.9))
    thr = base + max(3.0 * mad, 0.08 * (q - base), 1e-9)
    mask = (S == mx) & (S > thr)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)
    keep = (xs >= 3) & (xs <= 124) & (ys >= 3) & (ys <= 124)
    xs = xs[keep].astype(float)
    ys = ys[keep].astype(float)
    if xs.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)

    amp = S[ys.astype(int), xs.astype(int)].astype(float)
    # Prefer bright peaks but do not let illumination gradients starve the centre.
    maxamp = float(np.max(amp)) + 1e-9
    r2 = (xs - CX) ** 2 + (ys - CY) ** 2
    rank = amp + 0.12 * maxamp * np.exp(-r2 / (2.0 * 38.0 ** 2))
    if xs.size > MAXP:
        idx = np.argpartition(-rank, MAXP - 1)[:MAXP]
        xs, ys, amp, rank = xs[idx], ys[idx], amp[idx], rank[idx]

    xc = xs.copy()
    yc = ys.copy()
    gy, gx = np.mgrid[-1:2, -1:2].astype(float)
    for k in range(xs.size):
        y0 = int(ys[k])
        x0 = int(xs[k])
        loc = S[y0 - 1:y0 + 2, x0 - 1:x0 + 2]
        if loc.shape != (3, 3):
            continue
        w = np.maximum(loc - 0.12 * loc[1, 1], 0.0) ** 2
        sw = float(w.sum())
        if sw > 1e-12:
            dx = float((w * gx).sum() / sw)
            dy = float((w * gy).sum() / sw)
            xc[k] = xs[k] + np.clip(dx, -0.7, 0.7)
            yc[k] = ys[k] + np.clip(dy, -0.7, 0.7)

    pts = np.stack((xc, yc), axis=1)
    return pts, amp


def _coarse_cands(RA, RB, sig):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    w = np.exp(-((X - CX) ** 2 + (Y - CY) ** 2) / (2.0 * 17.0 ** 2))
    PA = np.maximum(RA - 0.25 * sig, 0.0) * w
    PB = np.maximum(RB - 0.25 * sig, 0.0)
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)
    ).real)
    c0 = n0 // 2
    c1 = n1 // 2
    rad = 13
    S = C[c0 - rad:c0 + rad + 1, c1 - rad:c1 + rad + 1]
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.nonzero((S == mx) & (S > 0.0))
    if ys.size == 0:
        jj, ii = np.unravel_index(np.argmax(S), S.shape)
        ys = np.array([jj])
        xs = np.array([ii])
    vals = S[ys, xs]
    order = np.argsort(-vals)
    out = []
    for k in order:
        jj, ii = int(ys[k]), int(xs[k])
        if len(out) >= 5:
            break
        u = float(ii - rad)
        v = float(jj - rad)
        if 0 < ii < S.shape[1] - 1:
            u += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
        if 0 < jj < S.shape[0] - 1:
            v += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
        # Keep only well-separated hypotheses.
        if all((u - a) ** 2 + (v - b) ** 2 > 1.5 ** 2 for a, b in out):
            out.append((u, v))
    if not out:
        out = [(0.0, 0.0)]
    return out


def _eval_field(p, x, y):
    xn = (x - CX) / SCALE
    yn = (y - CY) / SCALE
    U = p[0] + p[1] * xn + p[2] * yn
    V = p[3] + p[4] * xn + p[5] * yn
    return U, V


def _fit_affine(xa, ya, xb, yb, ampA, ampB):
    n = xa.size
    if n == 0:
        return None
    xn = (xa - CX) / SCALE
    yn = (ya - CY) / SCALE
    phi = np.stack((np.ones(n, float), xn, yn), axis=1)
    du = xb - xa
    dv = yb - ya

    wpos = np.exp(-((xa - CX) ** 2 + (ya - CY) ** 2) /
                  (2.0 * 15.0 ** 2))
    medamp = float(np.median(np.sqrt(np.maximum(ampA * ampB, 0.0)))) + 1e-9
    wa = np.clip(np.sqrt(np.maximum(ampA * ampB, 0.0)) / medamp, 0.35, 2.0)
    base_w = wpos * wa

    if n < 4:
        w = base_w + 1e-12
        sw = float(w.sum())
        return np.array([float((w * du).sum() / sw), 0.0, 0.0,
                         float((w * dv).sum() / sw), 0.0, 0.0], float)

    w = base_w.copy()
    coef = np.zeros((3, 2), float)
    for it in range(4):
        H = phi.T @ (phi * w[:, None])
        rhs = phi.T @ (w[:, None] * np.stack((du, dv), axis=1))
        tr = float(np.trace(H)) / 3.0 + 1e-12
        H[0, 0] += 1e-9 * tr
        H[1, 1] += 0.004 * tr
        H[2, 2] += 0.004 * tr
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(H, rhs, rcond=None)[0]
        if not np.all(np.isfinite(coef)):
            coef[:] = 0.0
            sw = float(base_w.sum()) + 1e-12
            coef[0, 0] = float((base_w * du).sum() / sw)
            coef[0, 1] = float((base_w * dv).sum() / sw)
            break
        res_u = du - phi @ coef[:, 0]
        res_v = dv - phi @ coef[:, 1]
        rr = np.sqrt(res_u * res_u + res_v * res_v)
        sc = max(0.35, 0.60 * 1.4826 * float(np.median(rr)))
        w = base_w / (1.0 + (rr / sc) ** 2)
    return np.array([coef[0, 0], coef[1, 0], coef[2, 0],
                     coef[0, 1], coef[1, 1], coef[2, 1]], float)


def _match_initial(pa, pb, cands, radius=1.7):
    N = pa.shape[0]
    M = pb.shape[0]
    if N == 0 or M == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, float)
    best_d2 = np.full(N, np.inf, float)
    best_b = np.full(N, -1, int)
    for du, dv in cands:
        pred = pa + np.array([du, dv])
        dx = pred[:, 0:1] - pb[None, :, 0]
        dy = pred[:, 1:2] - pb[None, :, 1]
        d2 = dx * dx + dy * dy
        ib = np.argmin(d2, axis=1)
        v = d2[np.arange(N), ib]
        better = v < best_d2
        best_d2[better] = v[better]
        best_b[better] = ib[better]
    ok = (best_b >= 0) & (best_d2 < radius * radius)
    ia = np.nonzero(ok)[0]
    ib = best_b[ok]
    if ia.size == 0:
        return ia, ib, np.zeros(0, float)
    dd = np.sqrt(best_d2[ok])
    # One A and one B per match; keep the closest claimant for collision cases.
    order = np.argsort(dd)
    seen = set()
    keep = []
    for q in order:
        b = int(ib[q])
        if b not in seen:
            seen.add(b)
            keep.append(q)
    keep = np.array(keep, int)
    return ia[keep], ib[keep], dd[keep]


def _match_affine(pa, pb, p, radius=1.35):
    N = pa.shape[0]
    M = pb.shape[0]
    if N == 0 or M == 0:
        return np.zeros(0, int), np.zeros(0, int)
    U, V = _eval_field(p, pa[:, 0], pa[:, 1])
    pred = pa + np.stack((U, V), axis=1)
    dx = pred[:, 0:1] - pb[None, :, 0]
    dy = pred[:, 1:2] - pb[None, :, 1]
    d2 = dx * dx + dy * dy
    ib = np.argmin(d2, axis=1)
    ia_rev = np.argmin(d2, axis=0)
    dA = d2[np.arange(N), ib]
    ok = (dA < radius * radius) & (ia_rev[ib] == np.arange(N))
    ia = np.nonzero(ok)[0]
    return ia, ib[ok]


def _solve(pa, ampA, pb, ampB, cands):
    if pa.shape[0] == 0 or pb.shape[0] == 0:
        if cands:
            return np.array([cands[0][0], 0.0, 0.0,
                             cands[0][1], 0.0, 0.0], float)
        return np.zeros(6, float)

    ia, ib, _ = _match_initial(pa, pb, cands, radius=1.75)
    if ia.size >= 3:
        p = _fit_affine(pa[ia, 0], pa[ia, 1], pb[ib, 0], pb[ib, 1],
                        ampA[ia], ampB[ib])
    else:
        p = None
    if p is None or not np.all(np.isfinite(p)):
        if cands:
            p = np.array([cands[0][0], 0.0, 0.0,
                          cands[0][1], 0.0, 0.0], float)
        else:
            p = np.zeros(6, float)

    for step in range(3):
        ia, ib = _match_affine(pa, pb, p, radius=1.35 if step < 2 else 1.05)
        if ia.size < 3:
            ia, ib, _ = _match_initial(pa, pb, cands, radius=1.75)
            if ia.size < 3:
                break
        q = _fit_affine(pa[ia, 0], pa[ia, 1], pb[ib, 0], pb[ib, 1],
                        ampA[ia], ampB[ib])
        if q is not None and np.all(np.isfinite(q)):
            p = q
        else:
            break
    return p


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    RA, sigA = _prep(A, G)
    RB, sigB = _prep(B, G)
    sig = max(sigA, sigB)

    pa, ampA = _peaks(RA, sigA)
    pb, ampB = _peaks(RB, sigB)

    cands = _coarse_cands(RA, RB, sig)
    cands_rev = [(-u, -v) for (u, v) in cands]

    p1 = _solve(pa, ampA, pb, ampB, cands)
    p2 = _solve(pb, ampB, pa, ampA, cands_rev)

    u = 0.5 * (p1[0] - p2[0])
    v = 0.5 * (p1[3] - p2[3])
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -15.0, 15.0)), float(np.clip(v, -15.0, 15.0))
