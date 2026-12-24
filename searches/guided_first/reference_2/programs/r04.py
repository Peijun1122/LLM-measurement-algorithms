import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-14:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.65, 0.65))


_ay = np.array([-1.0, 0.0, 1.0])
_gy, _gx = np.meshgrid(_ay, _ay, indexing='ij')
_DES = np.stack([
    np.ones(9), _gx.ravel(), _gy.ravel(),
    (_gx * _gx).ravel(), (_gx * _gy).ravel(), (_gy * _gy).ravel()
], axis=1)
_PINV = np.linalg.pinv(_DES)


def _subpix(I, y, x):
    V = I[y - 1:y + 2, x - 1:x + 2]
    c0 = float(I[y, x])
    try:
        co = _PINV @ V.ravel()
        bx, by, qxx, qxy, qyy = co[1], co[2], co[3], co[4], co[5]
        det = 4.0 * qxx * qyy - qxy * qxy
        if qxx < -1e-12 and qyy < -1e-12 and det > 1e-12:
            H = np.array([[2.0 * qxx, qxy], [qxy, 2.0 * qyy]])
            dx, dy = np.linalg.solve(H, -np.array([bx, by]))
            if np.isfinite(dx) and np.isfinite(dy) and abs(dx) < 0.8 and abs(dy) < 0.8:
                return y + dy, x + dx
    except Exception:
        pass
    dx = _p3(float(I[y, x - 1]), c0, float(I[y, x + 1]))
    dy = _p3(float(I[y - 1, x]), c0, float(I[y + 1, x]))
    return y + dy, x + dx


def _peaks(I):
    mx = nd.maximum_filter(I, size=3, mode='nearest')
    med = float(np.median(I))
    mad = float(np.median(np.abs(I - med))) + 1e-9
    thr = med + 3.0 * 1.4826 * mad
    mask = (I >= mx) & (I > thr)
    mask[:2, :] = False
    mask[-2:, :] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2))
    out = []
    for y, x in zip(ys, xs):
        py, px = _subpix(I, int(y), int(x))
        if np.isfinite(py) and np.isfinite(px):
            out.append((py, px))
    if not out:
        return np.zeros((0, 2))
    return np.asarray(out, float)


def _initial(C, D):
    n = C.shape[0]
    y, x = np.mgrid[:n, :n].astype(float)
    c0 = (n - 1) / 2.0
    sig = 10.5
    w = np.exp(-((x - c0) ** 2 + (y - c0) ** 2) / (2.0 * sig * sig))

    a = (C - C.mean()) * w
    b = D - D.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 8
    mid = n // 2
    S = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    iy = min(max(iy, 1), 2 * R - 1)
    ix = min(max(ix, 1), 2 * R - 1)
    u = (ix - R) + _p3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1])
    v = (iy - R) + _p3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix])
    return float(u), float(v)


def _match(PA, PB, pred_u, pred_v, rad, center):
    # PA/PB are (y, x). pred_u/v are arrays giving displacement at PA.
    if len(PA) == 0 or len(PB) == 0:
        return np.zeros((0, 5), float)
    pred_y = PA[:, 0] + pred_v
    pred_x = PA[:, 1] + pred_u

    # only a useful neighbourhood of the centre is needed
    rr = (PA[:, 0] - center) ** 2 + (PA[:, 1] - center) ** 2
    use = np.nonzero(rr < (rad * 2.2 + 14.0) ** 2)[0]
    if use.size == 0:
        return np.zeros((0, 5), float)

    d2 = (pred_y[use, None] - PB[None, :, 0]) ** 2 + \
         (pred_x[use, None] - PB[None, :, 1]) ** 2
    jbest = np.argmin(d2, axis=1)
    dbest = d2[np.arange(use.size), jbest]

    # mutual nearest neighbour
    ibest_for_b = np.argmin(d2, axis=0)
    keep = []
    for k, ai in enumerate(use):
        jb = int(jbest[k])
        if dbest[k] <= rad * rad and int(ibest_for_b[jb]) == k:
            keep.append((ai, jb, float(np.sqrt(dbest[k]))))
    if not keep:
        # relax mutual condition if sparse: best unique one-to-one greedy
        order = np.argsort(dbest)
        usedb = set()
        for k in order:
            if dbest[k] > rad * rad:
                break
            ai = int(use[k])
            jb = int(jbest[k])
            if jb not in usedb:
                usedb.add(jb)
                keep.append((ai, jb, float(np.sqrt(dbest[k]))))
    if not keep:
        return np.zeros((0, 5), float)

    m = np.zeros((len(keep), 5), float)
    for q, (ai, jb, dist) in enumerate(keep):
        # store particle position in A, measured displacement, match distance
        m[q, 0] = PA[ai, 0]
        m[q, 1] = PA[ai, 1]
        m[q, 2] = PB[jb, 1] - PA[ai, 1]
        m[q, 3] = PB[jb, 0] - PA[ai, 0]
        m[q, 4] = dist
    return m


def _fit(matches, center, sigma, quad=False):
    # return coefficients for u(y,x), v(y,x) in local coordinates
    y = matches[:, 0] - center
    x = matches[:, 1] - center
    du = matches[:, 2]
    dv = matches[:, 3]

    if quad and len(matches) >= 14:
        X = x / 18.0
        Y = y / 18.0
        B = np.stack([
            np.ones_like(X), X, Y,
            X * X - 0.5, X * Y, Y * Y - 0.5
        ], axis=1)
    else:
        X = x / 18.0
        Y = y / 18.0
        B = np.stack([np.ones_like(X), X, Y], axis=1)

    spatial = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    anti_near = 1.0 / (1.0 + (matches[:, 4] / 1.8) ** 2)
    w = spatial * anti_near

    coef = None
    for it in range(6):
        sw = np.sqrt(np.maximum(w, 1e-12))
        A = B * sw[:, None]
        Z = np.stack([du, dv], axis=1) * sw[:, None]
        # small ridge toward zero slope, needed only for degenerate layouts
        reg = 1e-4
        ATA = A.T @ A
        ATA[0, 0] += 1e-8
        for k in range(1, A.shape[1]):
            ATA[k, k] += reg * max(float(ATA[0, 0]), 1.0)
        try:
            coef = np.linalg.solve(ATA, A.T @ Z)
        except np.linalg.LinAlgError:
            coef, _, _, _ = np.linalg.lstsq(A, Z, rcond=None)
        if it == 5:
            break
        res = np.stack([du, dv], axis=1) - B @ coef
        rr = np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2)
        tau = max(1.4826 * float(np.median(rr)), 0.11)
        rob = 1.0 / (1.0 + (rr / (2.1 * tau)) ** 2)
        w = spatial * anti_near * rob
        if w.sum() < 1e-10:
            break
    return coef, B


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    RA = A - G
    RB = B - G
    # band-pass around the 2-3 pixel particle scale, without clipping noise
    C = nd.gaussian_filter(RA, 0.60, mode='nearest') - nd.gaussian_filter(RA, 3.8, mode='nearest')
    D = nd.gaussian_filter(RB, 0.60, mode='nearest') - nd.gaussian_filter(RB, 3.8, mode='nearest')

    u0, v0 = _initial(C, D)
    PA = _peaks(C)
    PB = _peaks(D)
    center = 63.5

    coef = None
    if len(PA) >= 4 and len(PB) >= 4:
        # progressively widen the neighbourhood as the local model is refined
        for rad, sigma, quad in ((13.0, 11.0, False), (23.0, 16.0, False), (34.0, 21.0, True)):
            if coef is None:
                pu = np.full(len(PA), u0)
                pv = np.full(len(PA), v0)
            else:
                y = (PA[:, 0] - center) / 18.0
                x = (PA[:, 1] - center) / 18.0
                if coef.shape[0] == 6:
                    B0 = np.stack([
                        np.ones_like(x), x, y,
                        x * x - 0.5, x * y, y * y - 0.5
                    ], axis=1)
                else:
                    B0 = np.stack([np.ones_like(x), x, y], axis=1)
                pred = B0 @ coef
                pu, pv = pred[:, 0], pred[:, 1]

            matches = _match(PA, PB, pu, pv, rad % 3.0 + 0.0, center)  # replaced below
            # matching radius should be about one mean particle spacing / local variation
            mr = 3.0 if coef is None else (2.3 if quad is False else 1.9)
            matches = _match(PA, PB, pu, pv, mr, center)
            rr = (matches[:, 0] - center) ** 2 + (matches[:, 1] - center) ** 2 if len(matches) else np.array([])
            if len(matches) >= 5:
                sel = rr <= (rad + 4.0) ** 2
                mm = matches[sel] if np.any(sel) else matches
                if len(mm) >= 3:
                    coef, _ = _fit(mm, center, sigma, quad=quad)

    if coef is None or not np.all(np.isfinite(coef)):
        u, v = u0, v0
    else:
        u = float(coef[0, 0])
        v = float(coef[0, 1])
        if coef.shape[0] == 6:
            # mean over central 10x10: E[x^2]=E[y^2]=8.25 in pixel^2;
            # x,y in the fit are divided by 18, so multiply by 8.25/18^2.
            fac = 8.25 / (18.0 * 18.0)
            u += float(coef[3, 0] + coef[5, 0]) * fac
            v += float(coef[3, 1] + coef[5, 1]) * fac

    # reject a catastrophic fit and fall back to the coarse local correlation
    if not (np.isfinite(u) and np.isfinite(v)) or abs(u - u0) > 6.0 or abs(v - v0) > 6.0:
        u, v = u0, v0
    return float(u), float(v)
