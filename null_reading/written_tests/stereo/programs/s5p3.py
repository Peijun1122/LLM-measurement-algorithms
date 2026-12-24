import numpy as np
from scipy.ndimage import uniform_filter, maximum_filter


def _harris(img, max_pts=140, min_dist=3):
    img = np.asarray(img, dtype=np.float64)
    gy, gx = np.gradient(img)
    sxx = uniform_filter(gx * gx, 5, mode='nearest')
    syy = uniform_filter(gy * gy, 5, mode='nearest')
    sxy = uniform_filter(gx * gy, 5, mode='nearest')
    det = sxx * syy - sxy * sxy
    tr = sxx + syy
    resp = det - 0.04 * tr * tr

    resp[:5, :] = 0.0
    resp[-5:, :] = 0.0
    resp[:, :5] = 0.0
    resp[:, -5:] = 0.0

    peak = maximum_filter(resp, size=3, mode='nearest')
    mask = (resp >= peak) & (resp > 1e-6)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros(0, int), np.zeros(0, int)

    vals = resp[ys, xs]
    order = np.argsort(-vals)
    ys, xs = ys[order], xs[order]

    mx = float(vals[order[0]]) if vals.size else 0.0
    thresh = 0.02 * mx

    sel_y, sel_x = [], []
    for y, x in zip(ys, xs):
        if resp[y, x] < thresh:
            break
        ok = True
        for py, px in zip(sel_y, sel_x):
            if (y - py) ** 2 + (x - px) ** 2 < min_dist * min_dist:
                ok = False
                break
        if ok:
            sel_y.append(int(y))
            sel_x.append(int(x))
        if len(sel_y) >= max_pts:
            break
    return np.array(sel_y, dtype=np.int64), np.array(sel_x, dtype=np.int64)


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    n = L.shape[0]
    ncol = R.shape[1]

    rad = 5
    oy, ox = np.meshgrid(np.arange(-rad, rad + 1),
                         np.arange(-rad, rad + 1), indexing='ij')
    oy = oy.ravel().astype(np.int64)
    ox = ox.ravel().astype(np.int64)
    P = oy.size
    Lflat = L.ravel()
    Rflat = R.ravel()

    ys, xs = _harris(L, max_pts=140, min_dist=3)

    # Always include a few grid points so weak texture still yields samples.
    if ys.size < 20:
        gy, gx = np.meshgrid(np.arange(8, 58, 12), np.arange(8, 58, 12),
                             indexing='ij')
        gy = gy.ravel()
        gx = gx.ravel()
        ys = np.concatenate([ys, gy])
        xs = np.concatenate([xs, gx])

    if ys.size == 0:
        ys = np.array([32])
        xs = np.array([32])

    K = ys.size

    # Left windows, zero-mean and normalized.
    lr = ys[:, None] + oy[None, :]
    lc = xs[:, None] + ox[None, :]
    Lw = Lflat[lr * n + lc]
    Lw = Lw - Lw.mean(axis=1, keepdims=True)
    Lnorm = np.sqrt((Lw * Lw).sum(axis=1)) + 1e-6

    scores = np.full((K, 61), -1.0, dtype=np.float64)

    base_r = lr * ncol
    base_c0 = xs[:, None] + 64 + ox[None, :]

    for d in range(61):
        cols = base_c0 - d
        ok = (cols >= 0) & (cols < ncol)
        cols_c = np.clip(cols, 0, ncol - 1)
        Rw = Rflat[base_r + cols_c]
        meanR = Rw.mean(axis=1, keepdims=True)
        Rw = Rw - meanR
        Rnorm = np.sqrt((Rw * Rw).sum(axis=1)) + 1e-6
        s = (Lw * Rw).sum(axis=1) / (Lnorm * Rnorm)
        s = np.where(ok.all(axis=1), s, -1.0)
        scores[:, d] = s

    best_i = np.argmax(scores, axis=1)
    best_s = scores[np.arange(K), best_i]

    # Subpixel parabolic interpolation of the correlation peak.
    off = np.zeros(K, dtype=np.float64)
    curv = np.zeros(K, dtype=np.float64)
    for k in range(K):
        i = int(best_i[k])
        if 0 < i < 60:
            sm = scores[k, i - 1]
            s0 = scores[k, i]
            sp = scores[k, i + 1]
            den = sm - 2.0 * s0 + sp
            curv[k] = -den
            if den < -1e-6:
                off[k] = 0.5 * (sm - sp) / den
    off = np.clip(off, -0.7, 0.7)
    d_est = best_i.astype(np.float64) + off

    # Uniqueness: second-best peak away from the main one.
    uniq = np.ones(K, dtype=np.float64)
    for k in range(K):
        i = int(best_i[k])
        far = np.ones(61, dtype=bool)
        lo = max(0, i - 3)
        hi = min(61, i + 4)
        far[lo:hi] = False
        if far.any():
            second = float(scores[k, far].max())
            uniq[k] = best_s[k] - second

    conf = np.clip((best_s - 0.35) / 0.5, 0.0, 1.0)
    conf = conf * np.clip(uniq / 0.06, 0.0, 1.0)
    conf = conf * np.clip(curv / 0.004, 0.0, 1.0)
    good = (best_s > 0.45) & (uniq > 0.015) & (curv > 1e-4)
    conf = np.where(good, conf, 0.0)

    if conf.sum() < 1e-9:
        # Dense fallback at the centre only.
        ry, rx = np.meshgrid(np.arange(32 - 7, 32 + 8),
                             np.arange(32 - 7, 32 + 8), indexing='ij')
        ry = ry.ravel()
        rx = rx.ravel()
        lw = Lflat[ry * n + rx]
        lw = lw - lw.mean()
        ln = np.sqrt((lw * lw).sum()) + 1e-6
        sc = np.full(61, -1.0)
        for d in range(61):
            cols = rx + 64 - d
            if cols.min() < 0 or cols.max() >= ncol:
                continue
            rw = Rflat[ry * ncol + cols]
            rw = rw - rw.mean()
            rn = np.sqrt((rw * rw).sum()) + 1e-6
            sc[d] = float((lw * rw).sum() / (ln * rn))
        i = int(np.argmax(sc))
        val = float(i)
        if 0 < i < 60:
            sm, s0, sp = sc[i - 1], sc[i], sc[i + 1]
            den = sm - 2.0 * s0 + sp
            if den < -1e-6:
                val += float(np.clip(0.5 * (sm - sp) / den, -0.7, 0.7))
        return float(np.clip(val, 0.0, 60.0))

    cx = (xs.astype(np.float64) - 32.0) / 32.0
    cy = (ys.astype(np.float64) - 32.0) / 32.0
    r2 = ((xs - 32.0) ** 2 + (ys - 32.0) ** 2).astype(np.float64)
    spatial = np.exp(-r2 / (2.0 * 20.0 ** 2))
    w0 = conf * spatial

    X = np.stack([np.ones(K), cx, cy], axis=1)
    w = w0.copy()
    beta = np.array([float(np.median(d_est)), 0.0, 0.0])

    for scale in (8.0, 4.0, 2.5, 1.6, 1.2, 1.0):
        A = X.T @ (w[:, None] * X)
        rhs = X.T @ (w * d_est)
        A += np.diag([1e-9, 1e-7, 1e-7])
        try:
            beta = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(A, rhs, rcond=None)[0]
        res = d_est - X @ beta
        robust = 1.0 / (1.0 + (res / scale) ** 2)
        w = w0 * robust
        if w.sum() < 1e-12:
            w = w0.copy()
            break

    plane_c = float(beta[0])

    # Refine using well-matched samples close to the centre, inliers to plane.
    res = np.abs(d_est - (X @ beta))
    local = w0 * (res < 2.5)
    if local.sum() > 1e-9:
        r2s = r2
        wl = conf * (res < 2.5) * np.exp(-r2s / (2.0 * 6.0 ** 2))
        if wl.sum() > 1e-9:
            order = np.argsort(d_est)
            dsort = d_est[order]
            wsort = wl[order]
            cs = np.cumsum(wsort)
            half = 0.5 * cs[-1]
            med = dsort[np.searchsorted(cs, half)]
            if abs(med - plane_c) < 3.0:
                plane_c = 0.5 * plane_c + 0.5 * float(med)

    if not np.isfinite(plane_c):
        plane_c = float(np.median(d_est[conf > 0])) if (conf > 0).any() else 0.0

    return float(np.clip(plane_c, 0.0, 60.0))
