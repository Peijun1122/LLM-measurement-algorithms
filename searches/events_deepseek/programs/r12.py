import numpy as np
from scipy.ndimage import gaussian_filter


def _ls(x, y, t):
    if t.size < 4:
        return 0.0, 0.0
    tc = t - t.mean()
    den = float(tc @ tc)
    if den <= 1e-18:
        return 0.0, 0.0
    u = float((tc @ x) / den)
    v = float((tc @ y) / den)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -900.0, 900.0)), float(np.clip(v, -900.0, 900.0))


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
    x, y, t, p = x[m], y[m], t[m], p[m]
    n = t.size
    if n < 12:
        return _ls(x, y, t)

    u0, v0 = _ls(x, y, t)

    # Deterministic time-uniform subsample for the pairwise Hough transform.
    M = 1300
    if n > M:
        idx = np.unique(np.linspace(0, n - 1, M).astype(np.int64))
    else:
        idx = np.arange(n, dtype=np.int64)
    xs = np.ascontiguousarray(x[idx])
    ys = np.ascontiguousarray(y[idx])
    ts = np.ascontiguousarray(t[idx])
    ps = np.ascontiguousarray(p[idx])
    ns = ts.size
    if ns < 60:
        return u0, v0

    K = 5
    bnd = np.linspace(0, ns, K + 1).astype(np.int64)
    D = 36.0
    DTV = 0.006

    dx_list = []
    dy_list = []
    dt_list = []
    tm_list = []
    mx_list = []
    my_list = []
    wt_list = []
    r0_list = []

    for bi in range(K):
        si, ei = int(bnd[bi]), int(bnd[bi + 1])
        if ei <= si:
            continue
        xa = xs[si:ei]
        ya = ys[si:ei]
        ta = ts[si:ei]
        pa = ps[si:ei]
        na = ei - si

        for bj in range(bi, K):
            sj, ej = int(bnd[bj]), int(bnd[bj + 1])
            if ej <= sj:
                continue
            xb = xs[sj:ej]
            yb = ys[sj:ej]
            tb = ts[sj:ej]
            pb = ps[sj:ej]

            dx = xb[None, :] - xa[:, None]
            dy = yb[None, :] - ya[:, None]
            dt = tb[None, :] - ta[:, None]

            mask = dt > DTV
            if bi == bj:
                ar = np.arange(na)[:, None]
                ac = np.arange(ej - sj)[None, :]
                mask &= ac > ar
            mask &= (pa[:, None] == pb[None, :])

            adx = np.abs(dx)
            ady = np.abs(dy)
            mask &= (adx < D) & (ady < D)
            mask &= (adx < 1000.0 * dt) & (ady < 1000.0 * dt)

            ii, jj = np.nonzero(mask)
            if ii.size == 0:
                continue

            dtv = dt[ii, jj]
            dxv = dx[ii, jj]
            dyv = dy[ii, jj]
            vx = dxv / dtv
            vy = dyv / dtv

            xmv = 0.5 * (xa[ii] + xb[jj])
            ymv = 0.5 * (ya[ii] + yb[jj])
            tmv = 0.5 * (ta[ii] + tb[jj])
            r0x = xmv - vx * tmv
            r0y = ymv - vy * tmv
            r0sq = r0x * r0x + r0y * r0y

            keep = (r0sq < 24.0 * 24.0) & (np.abs(vx) < 980.0) & (np.abs(vy) < 980.0)
            if not np.any(keep):
                continue

            dxv = dxv[keep]
            dyv = dyv[keep]
            dtv = dtv[keep]
            vx = vx[keep]
            vy = vy[keep]
            xmv = xmv[keep]
            ymv = ymv[keep]
            tmv = tmv[keep]
            r0sq = r0sq[keep]

            wdt = np.clip((dtv / 0.020) ** 2, 0.15, 2.5)

            dx_list.append(dxv)
            dy_list.append(dyv)
            dt_list.append(dtv)
            tm_list.append(tmv)
            mx_list.append(xmv)
            my_list.append(ymv)
            wt_list.append(wdt)
            r0_list.append((vx, vy, r0sq))

    if len(dx_list) == 0:
        return u0, v0

    dxv = np.concatenate(dx_list)
    dyv = np.concatenate(dy_list)
    dtv = np.concatenate(dt_list)
    tmv = np.concatenate(tm_list)
    mxv = np.concatenate(mx_list)
    myv = np.concatenate(my_list)
    wp = np.concatenate(wt_list)
    vx_all = np.concatenate([z[0] for z in r0_list])
    vy_all = np.concatenate([z[1] for z in r0_list])
    r0_all = np.concatenate([z[2] for z in r0_list])

    npair = dxv.size
    if npair < 80:
        return u0, v0

    # Hough vote: each pair votes for its own velocity, weighted by whether
    # its extrapolated trajectory crosses the patch centre at t = 0.
    VMAX = 900.0
    NB = 90
    BW = 2.0 * VMAX / NB
    ix = np.floor((vx_all + VMAX) / BW).astype(np.int64)
    iy = np.floor((vy_all + VMAX) / BW).astype(np.int64)
    inb = (ix >= 0) & (ix < NB) & (iy >= 0) & (iy < NB)
    if np.any(inb):
        wvote = wp[inb] * np.exp(-0.5 * r0_all[inb] / (9.5 * 9.5))
        ind = ix[inb] * NB + iy[inb]
        H = np.bincount(ind, weights=wvote, minlength=NB * NB).reshape(NB, NB)
        Hs = gaussian_filter(H, sigma=1.2, mode="constant")
    else:
        Hs = np.zeros((NB, NB), dtype=np.float64)

    order = np.argsort(Hs.ravel())[::-1]
    seeds = []
    for k in order[:400]:
        kk = int(k)
        cx = -VMAX + ((kk // NB) + 0.5) * BW
        cy = -VMAX + ((kk % NB) + 0.5) * BW
        if all((cx - a) ** 2 + (cy - b) ** 2 > 70.0 * 70.0 for a, b in seeds):
            seeds.append((float(cx), float(cy)))
        if len(seeds) >= 6:
            break

    for cand in ((u0, v0), (0.0, 0.0)):
        if all((cand[0] - a) ** 2 + (cand[1] - b) ** 2 > 45.0 * 45.0 for a, b in seeds):
            seeds.append(cand)
    if len(seeds) > 7:
        seeds = seeds[:7]
    if not seeds:
        seeds = [(u0, v0)]

    def refine(wx, wy, sigma, tau, iters, damp, lim):
        is2 = 1.0 / (sigma * sigma)
        it2 = 1.0 / (tau * tau)
        for _ in range(iters):
            ex = dxv - wx * dtv
            ey = dyv - wy * dtv
            mx = mxv - wx * tmv
            my = myv - wy * tmv
            q2 = (ex * ex + ey * ey) * is2 + (mx * mx + my * my) * it2
            q = wp * np.exp(-0.5 * np.minimum(q2, 1400.0))
            sq = float(q.sum())
            if sq <= 1e-30:
                break
            den = float(np.sum(q * (dtv * dtv * is2 + tmv * tmv * it2)))
            if den <= 1e-30:
                break
            gx = float(np.sum(q * (ex * dtv * is2 + mx * tmv * it2)))
            gy = float(np.sum(q * (ey * dtv * is2 + my * tmv * it2)))
            sx = gx / den
            sy = gy / den
            nrm = np.hypot(sx, sy)
            if nrm > lim:
                sx *= lim / nrm
                sy *= lim / nrm
            wx += damp * sx
            wy += damp * sy
            wx = float(np.clip(wx, -920.0, 920.0))
            wy = float(np.clip(wy, -920.0, 920.0))
            if np.hypot(sx, sy) < 0.25:
                break
        return float(wx), float(wy)

    def score(wx, wy, sigma, tau):
        ex = dxv - wx * dtv
        ey = dyv - wy * dtv
        mx = mxv - wx * tmv
        my = myv - wy * tmv
        q2 = ((ex * ex + ey * ey) / (sigma * sigma)
              + (mx * mx + my * my) / (tau * tau))
        return float(np.sum(wp * np.exp(-0.5 * np.minimum(q2, 1400.0))))

    # Coarse, stable mode seeking.
    sig_c = 4.2 if npair < 50000 else 3.7
    tau_c = 14.0 if npair < 50000 else 12.5
    coarse = []
    for sx, sy in seeds:
        rx, ry = refine(sx, sy, sig_c, tau_c, 4, 0.85, 340.0)
        sc = score(rx, ry, sig_c, tau_c)
        coarse.append((sc, rx, ry))
    coarse.sort(key=lambda z: z[0], reverse=True)
    coarse = coarse[:5]

    # Final, more local centre-pinned coherence.
    if npair > 130000:
        sig_f, tau_f = 1.85, 8.2
    elif npair > 60000:
        sig_f, tau_f = 2.00, 8.8
    elif npair > 22000:
        sig_f, tau_f = 2.25, 9.7
    else:
        sig_f, tau_f = 2.80, 11.5

    best_sc = -1.0e300
    best_u, best_v = u0, v0
    for _, sx, sy in coarse:
        rx, ry = refine(sx, sy, sig_f, tau_f, 7, 0.72, 260.0)
        sc = score(rx, ry, sig_f, tau_f)
        if sc > best_sc:
            best_sc = sc
            best_u, best_v = rx, ry

    if not (np.isfinite(best_u) and np.isfinite(best_v)):
        return u0, v0
    return float(np.clip(best_u, -900.0, 900.0)), float(np.clip(best_v, -900.0, 900.0))
