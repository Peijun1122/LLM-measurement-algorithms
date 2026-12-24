import numpy as np
from scipy import ndimage as nd

CEN = 63.5
OFFS = np.array([-36.0, -18.0, 0.0, 18.0, 36.0], float)
STEP = 18.0


def _sub_peak(C, j, i):
    def f(a, b, c):
        if a > 0.0 and b > 0.0 and c > 0.0:
            la, lb, lc = np.log(a), np.log(b), np.log(c)
            den = 2.0 * lb - la - lc
            if den > 1e-12:
                return float(np.clip(0.5 * (lc - la) / den, -0.65, 0.65))
        den = 2.0 * b - a - c
        if abs(den) < 1e-12:
            return 0.0
        return float(np.clip(0.5 * (c - a) / den, -0.65, 0.65))
    return f(C[j, i - 1], C[j, i], C[j, i + 1]), f(C[j - 1, i], C[j, i], C[j + 1, i])


def _corr_shift(a, b, R=10):
    n = a.shape[0]
    if n < 8:
        return 0.0, 0.0, 0.0
    w = np.outer(np.hanning(n), np.hanning(n))
    aa = (a - float(np.mean(a))) * w
    bb = (b - float(np.mean(b))) * w
    ea = float(np.sum(aa * aa))
    eb = float(np.sum(bb * bb))
    if ea < 1e-16 or eb < 1e-16:
        return 0.0, 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    c = n // 2
    R = int(min(max(R, 1), c - 2))
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j = c - R + jj
    i = c - R + ii
    sx, sy = _sub_peak(C, j, i)
    u = float((i - c) + sx)
    v = float((j - c) + sy)
    q = float(max(C[j, i], 0.0) / (np.sqrt(ea * eb) + 1e-12))
    return u, v, q


def _refine_translation(a, b, u, v):
    n = a.shape[0]
    aa = nd.gaussian_filter(a, 0.55, mode='nearest')
    bb = nd.gaussian_filter(b, 0.55, mode='nearest')
    Y, X = np.mgrid[:n, :n].astype(float)
    win = np.outer(np.hanning(n), np.hanning(n))
    ay, ax = np.gradient(aa)
    for _ in range(5):
        xx = X + u
        yy = Y + v
        ins = (xx >= 1.5) & (xx <= n - 2.5) & (yy >= 1.5) & (yy <= n - 2.5)
        bw = nd.map_coordinates(bb, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - aa
        ww = win * ins
        g2 = gx * gx + gy * gy
        den = float(np.sum(ww * g2))
        if den < 1e-14:
            break
        sc = np.sqrt(float(np.sum(ww * g2 * r * r)) / den) + 1e-6
        ww = ww / (1.0 + (r / (2.5 * sc)) ** 2)
        H00 = float(np.sum(ww * gx * gx))
        H01 = float(np.sum(ww * gx * gy))
        H11 = float(np.sum(ww * gy * gy))
        b0 = float(np.sum(ww * gx * r))
        b1 = float(np.sum(ww * gy * r))
        tr = H00 + H11
        H00 += 1e-8 * tr + 1e-12
        H11 += 1e-8 * tr + 1e-12
        det = H00 * H11 - H01 * H01
        if abs(det) < 1e-20:
            break
        du = (-H11 * b0 + H01 * b1) / det
        dv = (H01 * b0 - H00 * b1) / det
        du = float(np.clip(du, -0.5, 0.5))
        dv = float(np.clip(dv, -0.5, 0.5))
        u += du
        v += dv
        if abs(du) + abs(dv) < 1e-4:
            break
    return float(u), float(v)


def _symmetric_rigid(P, Q):
    u0, v0, _ = _corr_shift(P, Q, 11)
    uf, vf = _refine_translation(P, Q, u0, v0)
    ur0, vr0, _ = _corr_shift(Q, P, 11)
    ur, vr = _refine_translation(Q, P, ur0, vr0)
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    if (not np.isfinite(u)) or (not np.isfinite(v)):
        return float(u0), float(v0)
    return float(u), float(v)


def _detect_particles(R):
    D = nd.gaussian_filter(R, 0.80, mode='nearest') - nd.gaussian_filter(R, 2.20, mode='nearest')
    med = float(np.median(D))
    q15 = float(np.percentile(D, 15.0))
    sig = max((med - q15) / 1.036, 1e-6)
    mx = nd.maximum_filter(D, size=3, mode='nearest')
    M = (D == mx) & (D > med + 3.0 * sig)
    M[:4, :] = False
    M[-4:, :] = False
    M[:, :4] = False
    M[:, -4:] = False
    ys, xs = np.nonzero(M)
    if xs.size == 0:
        return np.zeros((0, 3), float)
    vals = D[ys, xs]
    if xs.size > 2600:
        k = np.argpartition(vals, -2600)[-2600:]
        ys, xs, vals = ys[k], xs[k], vals[k]
    out = np.empty((xs.size, 3), float)
    for k in range(xs.size):
        y = int(ys[k])
        x = int(xs[k])
        yl, yc, yr = D[y, x - 1], D[y, x], D[y, x + 1]
        xu, xc, xd = D[y - 1, x], D[y, x], D[y + 1, x]
        denx = yl - 2.0 * yc + yr
        deny = xu - 2.0 * xc + xd
        dx = 0.0 if abs(denx) < 1e-12 else float(np.clip(0.5 * (yl - yr) / denx, -0.5, 0.5))
        dy = 0.0 if abs(deny) < 1e-12 else float(np.clip(0.5 * (xu - xd) / deny, -0.5, 0.5))
        out[k, 0] = x + dx
        out[k, 1] = y + dy
        out[k, 2] = vals[k]
    return out


def _fill_grid(U, V, Q, gu, gv):
    m = U.shape[0]
    valid = (Q > 0.055) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 12.5)
    if not np.any(valid):
        return np.full_like(U, gu), np.full_like(V, gv), valid
    XX, YY = np.meshgrid(OFFS, OFFS)
    xv, yv = XX[valid], YY[valid]
    uv, vv = U[valid], V[valid]
    wv = np.maximum(Q[valid], 0.01) ** 2
    Uo, Vo = U.copy(), V.copy()
    for iy in range(m):
        for ix in range(m):
            if not valid[iy, ix]:
                d2 = (xv - OFFS[ix]) ** 2 + (yv - OFFS[iy]) ** 2
                ww = wv / (d2 + 80.0)
                s = float(np.sum(ww)) + 1e-12
                Uo[iy, ix] = float(np.sum(ww * uv) / s)
                Vo[iy, ix] = float(np.sum(ww * vv) / s)
    return Uo, Vo, valid


def _grid_flow(P, Q, w):
    m = len(OFFS)
    U = np.zeros((m, m), float)
    V = np.zeros((m, m), float)
    Qn = np.zeros((m, m), float)
    R = min(10, max(4, w // 2 - 2))
    h = w // 2
    for iy, oy in enumerate(OFFS):
        cy = int(round(CEN + oy))
        y0 = cy - h
        for ix, ox in enumerate(OFFS):
            cx = int(round(CEN + ox))
            x0 = cx - h
            a = P[y0:y0 + w, x0:x0 + w]
            b = Q[y0:y0 + w, x0:x0 + w]
            u, v, q = _corr_shift(a, b, R)
            U[iy, ix] = u
            V[iy, ix] = v
            Qn[iy, ix] = q
    return U, V, Qn


def _pred_grid(xs, ys, U, V):
    n = xs.size
    tx = np.clip((xs - CEN - OFFS[0]) / STEP, 0.0, len(OFFS) - 1.001)
    ty = np.clip((ys - CEN - OFFS[0]) / STEP, 0.0, len(OFFS) - 1.001)
    ix = np.minimum(tx.astype(int), len(OFFS) - 2)
    iy = np.minimum(ty.astype(int), len(OFFS) - 2)
    fx = tx - ix
    fy = ty - iy
    pu = np.empty(n, float)
    pv = np.empty(n, float)
    for k in range(n):
        y0 = iy[k]
        x0 = ix[k]
        u00, u01 = U[y0, x0], U[y0, x0 + 1]
        u10, u11 = U[y0 + 1, x0], U[y0 + 1, x0 + 1]
        v00, v01 = V[y0, x0], V[y0, x0 + 1]
        v10, v11 = V[y0 + 1, x0], V[y0 + 1, x0 + 1]
        vals_u = (u00, u01, u10, u11)
        vals_v = (v00, v01, v10, v11)
        spread = max(max(vals_u) - min(vals_u), max(vals_v) - min(vals_v))
        if spread > 1.35:
            ox = 0 if fx[k] < 0.5 else 1
            oy = 0 if fy[k] < 0.5 else 1
            pu[k] = (u00, u01, u10, u11)[oy * 2 + ox]
            pv[k] = (v00, v01, v10, v11)[oy * 2 + ox]
        else:
            a = 1.0 - fx[k]
            b = fx[k]
            c = 1.0 - fy[k]
            d = fy[k]
            pu[k] = c * (a * u00 + b * u01) + d * (a * u10 + b * u11)
            pv[k] = c * (a * v00 + b * v01) + d * (a * v10 + b * v11)
    return pu, pv


def _match(Ppos, Bpos, U, V, radius):
    if Ppos.shape[0] < 2 or Bpos.shape[0] < 2:
        return np.zeros((0, 4), float)
    ax = Ppos[:, 0]
    ay = Ppos[:, 1]
    pu, pv = _pred_grid(ax, ay, U, V)
    tx = ax + pu
    ty = ay + pv
    bx = Bpos[:, 0]
    by = Bpos[:, 1]
    # Restrict B to a generous neighbourhood of the tracked region
    keepb = (np.abs(bx - CEN) < 68.0) & (np.abs(by - CEN) < 68.0)
    bx = bx[keepb]
    by = by[keepb]
    if bx.size < 2:
        return np.zeros((0, 4), float)
    D2 = (tx[:, None] - bx[None, :]) ** 2 + (ty[:, None] - by[None, :]) ** 2
    jmin = np.argmin(D2, axis=1)
    dmin = D2[np.arange(tx.size), jmin]
    imin_for_b = np.argmin(D2, axis=0)
    mutual = (imin_for_b[jmin] == np.arange(tx.size)) & (dmin < radius * radius)
    idx = np.nonzero(mutual)[0]
    if idx.size == 0:
        return np.zeros((0, 4), float)
    jj = jmin[idx]
    out = np.empty((idx.size, 4), float)
    out[:, 0] = ax[idx]
    out[:, 1] = ay[idx]
    out[:, 2] = bx[jj] - ax[idx]
    out[:, 3] = by[jj] - ay[idx]
    return out


def _update_grid(U, V, matches):
    if matches.shape[0] < 5:
        return U, V
    mx = matches[:, 0]
    my = matches[:, 1]
    du = matches[:, 2]
    dv = matches[:, 3]
    Un = U.copy()
    Vn = V.copy()
    for iy, oy in enumerate(OFFS):
        ny = CEN + oy
        for ix, ox in enumerate(OFFS):
            nx = CEN + ox
            d2 = (mx - nx) ** 2 + (my - ny) ** 2
            sel = d2 < 13.0 * 13.0
            if np.count_nonzero(sel) < 4:
                continue
            ww = np.exp(-d2[sel] / (2.0 * 8.0 * 8.0)) + 1e-4
            wu = float(np.sum(ww * du[sel]) / np.sum(ww))
            wv = float(np.sum(ww * dv[sel]) / np.sum(ww))
            # Keep the update local to the existing prediction
            pred_u, pred_v = _pred_grid(np.array([nx]), np.array([ny]), U, V)
            wu = float(np.clip(wu, pred_u[0] - 2.2, pred_u[0] + 2.2))
            wv = float(np.clip(wv, pred_v[0] - 2.2, pred_v[0] + 2.2))
            Un[iy, ix] = wu
            Vn[iy, ix] = wv
    return Un, Vn


def _prune(matches):
    n = matches.shape[0]
    if n < 5:
        return matches
    keep = np.ones(n, bool)
    x = matches[:, 0]
    y = matches[:, 1]
    du = matches[:, 2]
    dv = matches[:, 3]
    for i in range(n):
        d2 = (x - x[i]) ** 2 + (y - y[i]) ** 2
        d2[i] = 1e9
        idx = np.nonzero(d2 < 9.0 * 9.0)[0]
        if idx.size < 3:
            continue
        idx = idx[np.argsort(d2[idx])[:5]]
        mu = float(np.median(du[idx]))
        mv = float(np.median(dv[idx]))
        if np.hypot(du[i] - mu, dv[i] - mv) > 1.25:
            keep[i] = False
    return matches[keep]


def _fit_quadratic(matches):
    x = (matches[:, 0] - CEN) / 32.0
    y = (matches[:, 1] - CEN) / 32.0
    du = matches[:, 2]
    dv = matches[:, 3]
    r2 = (matches[:, 0] - CEN) ** 2 + (matches[:, 1] - CEN) ** 2
    use = r2 < 46.0 * 46.0
    if np.count_nonzero(use) < 6:
        use = np.ones_like(r2, bool)
    x, y, du, dv, r2 = x[use], y[use], du[use], dv[use], r2[use]
    Phi = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    base = np.exp(-r2 / (2.0 * 25.0 * 25.0)) + 1e-5
    ww = base.copy()
    cu = np.zeros(6, float)
    cv = np.zeros(6, float)
    for _ in range(5):
        M = Phi.T @ (Phi * ww[:, None])
        tr = float(np.trace(M)) / 6.0 + 1e-12
        reg = np.array([1e-8, 2e-5, 2e-5, 2e-4, 2e-4, 2e-4], float) * tr
        M[np.diag_indices(6)] += reg
        try:
            cu = np.linalg.solve(M, Phi.T @ (ww * du))
            cv = np.linalg.solve(M, Phi.T @ (ww * dv))
        except Exception:
            break
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            break
        ru = du - Phi @ cu
        rv = dv - Phi @ cv
        rr = np.hypot(ru, rv)
        med = float(np.median(rr))
        sig = 1.4826 * float(np.median(np.abs(rr - med))) + 0.04
        sc = max(sig, 0.09)
        ww = base / (1.0 + (rr / (2.6 * sc)) ** 2)
    return cu, cv


def _non_uniform(U, V, Q, gu, gv):
    valid = (Q > 0.075) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 12.0)
    k = int(np.count_nonzero(valid))
    if k < 3:
        return False
    uu = U[valid]
    vv = V[valid]
    dev = np.hypot(uu - gu, vv - gv)
    if float(np.percentile(dev, 75.0)) > 0.58:
        return True
    if float(np.max(dev)) > 1.20 and float(np.median(dev)) > 0.28:
        return True
    if valid[2, 2] and np.hypot(U[2, 2] - gu, V[2, 2] - gv) > 0.72:
        return True
    if k >= 4:
        spanu = float(np.percentile(uu, 80.0) - np.percentile(uu, 20.0))
        spanv = float(np.percentile(vv, 80.0) - np.percentile(vv, 20.0))
        if np.hypot(spanu, spanv) > 1.25:
            return True
    return False


def _estimate_particles(P, Q, gu, gv):
    A = _detect_particles(P)
    B = _detect_particles(Q)
    if A.shape[0] < 12 or B.shape[0] < 12:
        return None
    dens = A.shape[0] / (128.0 * 128.0 / 100.0)
    dens = float(np.clip(dens, 0.5, 14.0))
    w = int(round(np.sqrt(1500.0 / dens)))
    w = int(np.clip(w, 20, 40))
    if w % 2:
        w += 1

    U, V, Qn = _grid_flow(P, Q, w)
    U, V, _ = _fill_grid(U, V, Qn, gu, gv)

    # Use particles within a wide central context for fitting and refinement
    rsel = (A[:, 0] - CEN) ** 2 + (A[:, 1] - CEN) ** 2 < 47.0 * 47.0
    Ap = A[rsel]
    if Ap.shape[0] < 8:
        return None

    r1 = 2.25 if dens > 5.0 else 2.8
    m1 = _match(Ap, B, U, V, r1)
    if m1.shape[0] < 5:
        return None

    U, V = _update_grid(U, V, m1)
    r2 = 1.65 if dens > 5.0 else 2.1
    m2 = _match(Ap, B, U, V, r2)
    if m2.shape[0] >= 6:
        matches = m2
    else:
        matches = m1

    matches = _prune(matches)
    if matches.shape[0] < 8:
        return None

    # Require that the tracked field is reasonably coherent with the predictor
    pu, pv = _pred_grid(matches[:, 0], matches[:, 1], U, V)
    err = np.hypot(matches[:, 2] - pu, matches[:, 3] - pv)
    if float(np.percentile(err, 80.0)) > 1.2:
        return None

    cu, cv = _fit_quadratic(matches)
    var = 8.25 / (32.0 * 32.0)
    fu = float(cu[0] + (cu[3] + cu[5]) * var)
    fv = float(cv[0] + (cv[3] + cv[5]) * var)

    # Exact central 10x10 residual correction from particles actually in the centre
    xc = matches[:, 0]
    yc = matches[:, 1]
    cen_mask = (np.abs(xc - CEN) <= 5.0) & (np.abs(yc - CEN) <= 5.0)
    nc = int(np.count_nonzero(cen_mask))
    if nc > 0:
        x0 = (xc[cen_mask] - CEN) / 32.0
        y0 = (yc[cen_mask] - CEN) / 32.0
        Phi0 = np.stack([np.ones_like(x0), x0, y0, x0 * x0, x0 * y0, y0 * y0], axis=1)
        ru = matches[cen_mask, 2] - Phi0 @ cu
        rv = matches[cen_mask, 3] - Phi0 @ cv
        shrink = {1: 0.35, 2: 0.55, 3: 0.70, 4: 0.82}.get(nc, 1.0)
        fu += shrink * float(np.mean(ru))
        fv += shrink * float(np.mean(rv))

    if (not np.isfinite(fu)) or (not np.isfinite(fv)) or abs(fu) > 14.0 or abs(fv) > 14.0:
        return None
    return float(fu), float(fv)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    # Replaced-by-G masked calls have many exact G pixels in both images
    if np.count_nonzero((A == G) & (B == G)) > 64:
        return _symmetric_rigid(P, Q)

    gu, gv, _ = _corr_shift(P, Q, 11)
    dens = 0.5 * (_est_count(P) + _est_count(Q))
    dens = float(np.clip(dens, 0.5, 14.0))
    w = int(round(np.sqrt(1500.0 / dens)))
    w = int(np.clip(w, 20, 40))
    if w % 2:
        w += 1

    U, V, Qn = _grid_flow(P, Q, w)
    if not _non_uniform(U, V, Qn, gu, gv):
        return _symmetric_rigid(P, Q)

    r = _estimate_particles(P, Q, gu, gv)
    if r is not None:
        return r
    return _symmetric_rigid(P, Q)


def _est_count(R):
    D = nd.gaussian_filter(R, 0.80, mode='nearest') - nd.gaussian_filter(R, 2.20, mode='nearest')
    med = float(np.median(D))
    q15 = float(np.percentile(D, 15.0))
    sig = max((med - q15) / 1.036, 1e-6)
    M = (D == nd.maximum_filter(D, size=3, mode='nearest')) & (D > med + 3.0 * sig)
    M[:4, :] = M[-4:, :] = False
    M[:, :4] = M[:, -4:] = False
    return float(np.count_nonzero(M)) / (128.0 * 128.0 / 100.0)
