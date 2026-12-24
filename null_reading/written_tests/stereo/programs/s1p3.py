import numpy as np
from scipy.ndimage import gaussian_filter


def _pyramid(img, n):
    pyr = [img]
    for _ in range(n - 1):
        a = pyr[-1]
        h, w = a.shape
        pyr.append(0.25 * (a[0:h:2, 0:w:2] + a[1:h:2, 0:w:2] +
                           a[0:h:2, 1:w:2] + a[1:h:2, 1:w:2]))
    return pyr


def _bilinear(img, ys, xs):
    H, W = img.shape
    x0f = np.floor(xs)
    y0f = np.floor(ys)
    x0 = x0f.astype(np.int64)
    y0 = y0f.astype(np.int64)
    fx = xs - x0f
    fy = ys - y0f
    x1 = x0 + 1
    y1 = y0 + 1
    ok = (x0 >= 0) & (y0 >= 0) & (x1 <= W - 1) & (y1 <= H - 1)
    x0c = np.clip(x0, 0, W - 1)
    x1c = np.clip(x1, 0, W - 1)
    y0c = np.clip(y0, 0, H - 1)
    y1c = np.clip(y1, 0, H - 1)
    v = (img[y0c, x0c] * (1 - fx) * (1 - fy) +
         img[y0c, x1c] * fx * (1 - fy) +
         img[y1c, x0c] * (1 - fx) * fy +
         img[y1c, x1c] * fx * fy)
    return v, ok


def _gn(Lv, Rv, Rxv, d0, a, b, cx, cy, offset, sigma, iters, allow_slopes):
    H, W = Lv.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    base_w = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) /
                      (2.0 * sigma * sigma)))
    n = 3 if allow_slopes else 1
    for _ in range(iters):
        dmap = d0 + a * (xx - cx) + b * (yy - cy)
        xs = xx + offset - dmap
        v, ok = _bilinear(Rv, yy, xs)
        gx, _ = _bilinear(Rxv, yy, xs)
        w = base_w * ok
        sw = w.sum()
        if sw < 1e-6:
            break
        mL = (w * Lv).sum() / sw
        mR = (w * v).sum() / sw
        r = (v - mR) - (Lv - mL)
        med = np.median(np.abs(r[ok])) if np.any(ok) else 0.0
        s = 1.4826 * med + 1.0
        q = w / (1.0 + (r / (2.0 * s)) ** 2)
        J = np.empty((H * W, n), dtype=np.float64)
        J[:, 0] = (-gx).ravel()
        if allow_slopes:
            J[:, 1] = (-gx * (xx - cx)).ravel()
            J[:, 2] = (-gx * (yy - cy)).ravel()
        qf = q.ravel()
        rf = r.ravel()
        Jw = J * qf[:, None]
        A = J.T @ Jw
        g = Jw.T @ rf
        A[np.diag_indices(n)] += 1e-4 * (np.trace(A) + 1e-6)
        try:
            delta = -np.linalg.solve(A, g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(delta)):
            break
        delta[0] = np.clip(delta[0], -2.0, 2.0)
        if allow_slopes:
            delta[1] = np.clip(delta[1], -0.3, 0.3)
            delta[2] = np.clip(delta[2], -0.3, 0.3)
        d0 += delta[0]
        if allow_slopes:
            a += delta[1]
            b += delta[2]
        if abs(delta[0]) < 1e-4:
            break
    return d0, a, b


def _cost(Lv, Rv, d0, a, b, cx, cy, offset, sigma):
    H, W = Lv.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    w = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) /
                 (2.0 * sigma * sigma)))
    dmap = d0 + a * (xx - cx) + b * (yy - cy)
    xs = xx + offset - dmap
    v, ok = _bilinear(Rv, yy, xs)
    w = w * ok
    sw = w.sum()
    if sw < 1e-6:
        return 1e9
    mL = (w * Lv).sum() / sw
    mR = (w * v).sum() / sw
    r = (v - mR) - (Lv - mL)
    return float((w * np.minimum(np.abs(r), 20.0)).sum() / sw)


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    L0 = gaussian_filter(L, 0.8)[0:64, 0:64]
    R0 = gaussian_filter(R, 0.8)[0:64, 0:128]
    nL = _pyramid(L0, 4)
    nR = _pyramid(R0, 4)

    # ---- initial discrete search at coarsest level (scale 1/8) ----
    Lv = nL[3]
    Rv = nR[3]
    sc = 2.0 ** -3
    offset = 64.0 * sc
    H, W = Lv.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    best = np.inf
    d = 0.0
    for dd in np.arange(0.0, 60.0 * sc + 1e-6, 0.25):
        xs = xx + offset - dd
        v, ok = _bilinear(Rv, yy, xs)
        if ok.sum() < 6:
            continue
        A_ = Lv[ok]
        B_ = v[ok]
        A_ = A_ - A_.mean()
        B_ = B_ - B_.mean()
        den = np.sqrt(np.var(A_) * np.var(B_)) + 1e-6
        c = -float((A_ * B_).mean() / den)
        if c < best:
            best = c
            d = dd

    a = 0.0
    b = 0.0

    # ---- coarse to fine Gauss-Newton ----
    for lvl in (3, 2, 1, 0):
        Lv = nL[lvl]
        Rv = nR[lvl]
        Rxv = np.gradient(Rv, axis=1)
        H, W = Lv.shape
        sc = 2.0 ** (-lvl)
        offset = 64.0 * sc
        cx = 32.0 * sc
        cy = 32.0 * sc
        sigma = 0.25 * W
        allow = (lvl <= 2)
        d, a, b = _gn(Lv, Rv, Rxv, d, a, b, cx, cy, offset, sigma,
                      iters=(14 if lvl == 3 else 8), allow_slopes=allow)
        if lvl > 0:
            d *= 2.0

    # ---- final refinement with two window scales; keep the better cost ----
    Lv = nL[0]
    Rv = nR[0]
    Rxv = np.gradient(Rv, axis=1)
    best_d = float(np.clip(d, 0.0, 60.0))
    best_c = np.inf
    center = np.clip(best_d, 0.0, 60.0)
    for sig in (0.20 * 64.0, 0.35 * 64.0):
        dd, aa, bb = _gn(Lv, Rv, Rxv, center, a, b, 32.0, 32.0, 64.0,
                         sig, iters=8, allow_slopes=True)
        dd = float(np.clip(dd, 0.0, 60.0))
        c = _cost(Lv, Rv, dd, aa, bb, 32.0, 32.0, 64.0, sig)
        if c < best_c:
            best_c = c
            best_d = dd

    return float(np.clip(best_d, 0.0, 60.0))
