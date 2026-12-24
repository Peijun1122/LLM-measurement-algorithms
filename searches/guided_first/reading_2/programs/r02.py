import numpy as np
from scipy import ndimage as nd

C = 63.5
MEAN_X2 = 8.25 / 100.0  # mean((x - 63.5)/10)^2 over pixels 59..68


def _sub(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _detect(fg):
    sm = nd.gaussian_filter(fg, 0.7, mode="nearest")
    bg = nd.gaussian_filter(fg, 3.0, mode="nearest")
    dog = sm - bg
    core = dog[4:-4, 4:-4]
    med = float(np.median(core))
    mad = 1.4826 * float(np.median(np.abs(core - med)))
    tiny = 1e-7 * (float(np.max(dog)) - med + 1.0)
    thr = med + max(1.9 * mad, tiny)

    mx = nd.maximum_filter(dog, size=5, mode="nearest")
    yy, xx = np.mgrid[:dog.shape[0], :dog.shape[1]]
    mask = (dog == mx) & (dog > thr)
    mask &= (xx >= 4) & (xx < dog.shape[1] - 4)
    mask &= (yy >= 4) & (yy < dog.shape[0] - 4)
    mask &= (np.abs(xx - C) < 60.0) & (np.abs(yy - C) < 60.0)

    py = yy[mask]
    px = xx[mask]
    vals = dog[py, px]

    if len(vals) < 4 and mad > 0.0:
        thr2 = med + max(1.0 * mad, tiny)
        mask = (dog == mx) & (dog > thr2)
        mask &= (xx >= 4) & (xx < dog.shape[1] - 4)
        mask &= (yy >= 4) & (yy < dog.shape[0] - 4)
        mask &= (np.abs(xx - C) < 60.0) & (np.abs(yy - C) < 60.0)
        py = yy[mask]
        px = xx[mask]
        vals = dog[py, px]

    if len(vals) == 0:
        return np.zeros((0, 3), dtype=float)

    if len(vals) > 280:
        keep = np.argpartition(vals, -280)[-280:]
        px = px[keep]
        py = py[keep]
        vals = vals[keep]

    out = np.empty((len(vals), 3), dtype=float)
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    for k in range(len(vals)):
        y = int(py[k])
        x = int(px[k])
        v = float(vals[k])
        patch = dog[y - 2:y + 3, x - 2:x + 3]
        w = np.maximum(patch - 0.15 * v, 0.0)
        sw = float(w.sum())
        if sw > 1e-12:
            cx = x + float((w.sum(axis=0) * grid).sum() / sw)
            cy = y + float((w.sum(axis=1) * grid).sum() / sw)
        else:
            cx, cy = float(x), float(y)
        out[k, 0] = cx
        out[k, 1] = cy
        out[k, 2] = v
    return out


def _eval(coeff_u, coeff_v, x, y):
    xn = (x - C) / 10.0
    yn = (y - C) / 10.0
    u = (coeff_u[0] + coeff_u[1] * xn + coeff_u[2] * yn +
         coeff_u[3] * xn * xn + coeff_u[4] * xn * yn +
         coeff_u[5] * yn * yn)
    v = (coeff_v[0] + coeff_v[1] * xn + coeff_v[2] * yn +
         coeff_v[3] * xn * xn + coeff_v[4] * xn * yn +
         coeff_v[5] * yn * yn)
    return u, v


def _mutual(P, Q, coeff_u, coeff_v, gate):
    na = P.shape[0]
    nb = Q.shape[0]
    if na == 0 or nb == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)

    sx = P[:, 0]
    sy = P[:, 1]
    du, dv = _eval(coeff_u, coeff_v, sx, sy)
    for _ in range(3):
        mx = sx + 0.5 * du
        my = sy + 0.5 * dv
        du, dv = _eval(coeff_u, coeff_v, mx, my)
    px = sx + du
    py = sy + dv

    dx = px[:, None] - Q[None, :, 0]
    dy = py[:, None] - Q[None, :, 1]
    D = dx * dx + dy * dy

    ib = np.argmin(D, axis=1)
    row = np.arange(na)
    da = D[row, ib]
    ia = np.argmin(D, axis=0)
    mutual = (ia[ib] == row) & (da < gate * gate)
    ai = np.where(mutual)[0]
    bi = ib[ai]
    return ai, bi, D[ai, bi]


def _fit_pairs(P, Q, sigma_sp, quadratic):
    n = P.shape[0]
    if n < 1:
        return None
    mid = 0.5 * (P + Q)
    dx = Q[:, 0] - P[:, 0]
    dy = Q[:, 1] - P[:, 1]
    rr = (mid[:, 0] - C) ** 2 + (mid[:, 1] - C) ** 2
    w_sp = np.exp(-rr / (2.0 * sigma_sp * sigma_sp))
    if float(w_sp.sum()) <= 1e-12:
        w_sp = np.ones(n, dtype=float)

    if quadratic and n >= 16:
        order = 2
    elif n >= 4:
        order = 1
    else:
        order = 0

    xn = (mid[:, 0] - C) / 10.0
    yn = (mid[:, 1] - C) / 10.0
    if order == 2:
        X = np.column_stack((np.ones(n), xn, yn, xn * xn, xn * yn, yn * yn))
    elif order == 1:
        X = np.column_stack((np.ones(n), xn, yn))
    else:
        X = np.ones((n, 1), dtype=float)
    k = X.shape[1]

    ws = float(w_sp.sum())
    mu = float((w_sp * dx).sum() / ws)
    mv = float((w_sp * dy).sum() / ws)
    pu = np.full(n, mu)
    pv = np.full(n, mv)
    cu = np.zeros(6)
    cv = np.zeros(6)
    cu[0] = mu
    cv[0] = mv

    for _ in range(4):
        ru = dx - pu
        rv = dy - pv
        r = np.sqrt(ru * ru + rv * rv)
        scale = max(1.4826 * float(np.median(r)), 0.06)
        rob = 1.0 / (1.0 + (r / (2.2 * scale)) ** 2)
        w = w_sp * rob
        sw = float(w.sum()) + 1e-12

        Xw = X * w[:, None]
        H = X.T @ Xw
        bu = Xw.T @ dx
        bv = Xw.T @ dy
        tr = float(np.trace(H))
        reg = 1e-8 * max(tr, 1e-9)
        H += np.eye(k) * reg
        if k == 6:
            H[3, 3] += 0.01 * sw
            H[4, 4] += 0.01 * sw
            H[5, 5] += 0.01 * sw
        try:
            au = np.linalg.solve(H, bu)
            av = np.linalg.solve(H, bv)
        except np.linalg.LinAlgError:
            au = np.linalg.lstsq(H, bu, rcond=None)[0]
            av = np.linalg.lstsq(H, bv, rcond=None)[0]

        cu[:] = 0.0
        cv[:] = 0.0
        cu[:k] = au
        cv[:k] = av
        pu = X @ au
        pv = X @ av

    return cu, cv


def _phase_fallback(A, B, G):
    n = A.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((xx - C) ** 2 + (yy - C) ** 2) / (2.0 * 28.0 ** 2))
    a = (A - G) * w
    b = (B - G) * w
    a -= a.mean()
    b -= b.mean()
    corr = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) *
                                       np.fft.fft2(b)).real)
    mid = n // 2
    R = 9
    sub = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    jj = int(np.clip(j, 1, 2 * R - 1))
    ii = int(np.clip(i, 1, 2 * R - 1))
    u = (jj - R) + _sub(sub[ii, jj - 1], sub[ii, jj], sub[ii, jj + 1])
    v = (ii - R) + _sub(sub[ii - 1, jj], sub[ii, jj], sub[ii + 1, jj])
    return float(u), float(v)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    fgA = A - G
    fgB = B - G
    PA = _detect(fgA)
    PB = _detect(fgB)

    if PA.shape[0] < 3 or PB.shape[0] < 3:
        return _phase_fallback(A, B, G)

    P = PA[:, :2]
    Q = PB[:, :2]

    # Pair-difference histogram, weighted toward pair midpoints near the centre.
    dx = Q[None, :, 0] - P[:, None, 0]
    dy = Q[None, :, 1] - P[:, None, 1]
    mx = 0.5 * (P[:, None, 0] + Q[None, :, 0])
    my = 0.5 * (P[:, None, 1] + Q[None, :, 1])
    d2 = dx * dx + dy * dy
    mr2 = (mx - C) ** 2 + (my - C) ** 2
    mask = (d2 < 90.0) & (mr2 < 50.0 * 50.0)

    if not np.any(mask):
        return _phase_fallback(A, B, G)

    dxf = dx[mask]
    dyf = dy[mask]
    ww = np.exp(-mr2[mask] / (2.0 * 20.0 ** 2))

    step = 0.5
    R0 = 10.0
    nbin = 41
    ix = np.floor((dxf + R0) / step + 0.5).astype(int)
    iy = np.floor((dyf + R0) / step + 0.5).astype(int)
    ok = (ix >= 0) & (ix < nbin) & (iy >= 0) & (iy < nbin)
    hist = np.zeros((nbin, nbin), dtype=float)
    np.add.at(hist, (iy[ok], ix[ok]), ww[ok])
    hist = nd.gaussian_filter(hist, 1.0, mode="constant")

    hmax = nd.maximum_filter(hist, size=3, mode="constant")
    py, px = np.where((hist == hmax) & (hist > 0.0))
    if len(py) == 0:
        return _phase_fallback(A, B, G)
    vals = hist[py, px]
    order = np.argsort(vals)[::-1][:12]

    candidates = []
    for idx in order:
        cy = int(py[idx])
        cx = int(px[idx])
        u = cy * 0.0 + (cx * step - R0)
        v = cy * step - R0
        if u * u + v * v < 95.0:
            candidates.append((u, v, float(vals[idx])))

    if not candidates:
        return _phase_fallback(A, B, G)

    # Evaluate candidates by how well they match particles near the centre.
    evals = []
    for u0, v0, _ in candidates[:8]:
        cu = np.zeros(6)
        cv = np.zeros(6)
        cu[0] = u0
        cv[0] = v0
        ai, bi, D = _mutual(P, Q, cu, cv, 4.0)
        if len(ai) == 0:
            evals.append((0.0, u0, v0, ai, bi, D))
            continue
        mrx = 0.5 * (P[ai, 0] + Q[bi, 0]) - C
        mry = 0.5 * (P[ai, 1] + Q[bi, 1]) - C
        score = float(np.sum(np.exp(-(mrx * mrx + mry * mry) / (2.0 * 10.0 ** 2)) *
                             np.exp(-D / (2.0 * 1.0 ** 2))))
        evals.append((score, u0, v0, ai, bi, D))

    evals.sort(key=lambda z: z[0], reverse=True)
    maxscore = evals[0][0]
    if maxscore <= 1e-9:
        return _phase_fallback(A, B, G)

    # Combine several significant flow branches (important for shear layers).
    collected_a = []
    collected_b = []
    collected_d = []
    used_evals = 0
    for sc, u0, v0, ai, bi, D in evals:
        if sc < 0.15 * maxscore or used_evals >= 5:
            continue
        if len(ai) == 0:
            continue
        collected_a.append(ai)
        collected_b.append(bi)
        collected_d.append(D)
        used_evals += 1

    if not collected_a:
        return _phase_fallback(A, B, G)

    ia_all = np.concatenate(collected_a)
    ib_all = np.concatenate(collected_b)
    id_all = np.concatenate(collected_d)
    sort_ids = np.argsort(id_all)

    usedA = set()
    usedB = set()
    accA = []
    accB = []
    for k in sort_ids:
        a_idx = int(ia_all[k])
        b_idx = int(ib_all[k])
        if a_idx in usedA or b_idx in usedB:
            continue
        usedA.add(a_idx)
        usedB.add(b_idx)
        accA.append(a_idx)
        accB.append(b_idx)

    if len(accA) < 3:
        return _phase_fallback(A, B, G)

    accA = np.array(accA, dtype=int)
    accB = np.array(accB, dtype=int)
    coeff_u, coeff_v = _fit_pairs(P[accA], Q[accB], 24.0, False)

    stages = ((3.5, 22.0, False),
              (2.5, 19.0, False),
              (1.7, 16.0, True),
              (1.3, 15.0, True))

    good_count = len(accA)
    for gate, sigma_sp, quad in stages:
        ai, bi, D = _mutual(P, Q, coeff_u, coeff_v, gate)
        if len(ai) < 3:
            break
        fitted = _fit_pairs(P[ai], Q[bi], sigma_sp, quad)
        if fitted is not None:
            coeff_u, coeff_v = fitted
            good_count = len(ai)

    if good_count < 3:
        return _phase_fallback(A, B, G)

    # Mean displacement over the central 10 x 10 pixels (linear terms vanish,
    # cross term vanishes, quadratic terms contribute MEAN_X2).
    u = float(coeff_u[0] + MEAN_X2 * (coeff_u[3] + coeff_u[5]))
    v = float(coeff_v[0] + MEAN_X2 * (coeff_v[3] + coeff_v[5]))
    return u, v
