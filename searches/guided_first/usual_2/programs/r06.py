import numpy as np
from scipy import ndimage as nd
from scipy import signal


def _peak(C, R=10):
    n = C.shape[0]
    z = n // 2
    S = C[z - R:z + R + 1, z - R:z + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j, i = z - R + jj, z - R + ii

    def off(a, b, c):
        v = np.array([a, b, c], float)
        q = np.log(v) if np.all(v > 1e-12) else v
        den = q[0] - 2.0 * q[1] + q[2]
        if abs(den) < 1e-12 or not np.isfinite(den):
            return 0.0
        o = 0.5 * (q[0] - q[2]) / den
        return float(np.clip(o, -0.5, 0.5)) if np.isfinite(o) else 0.0

    ox = off(C[j, max(i - 1, 0)], C[j, i], C[j, min(i + 1, n - 1)])
    oy = off(C[max(j - 1, 0), i], C[j, i], C[min(j + 1, n - 1), i])
    return float(i - z + ox), float(j - z + oy)


def _parab_off(l, c, r):
    den = l - 2.0 * c + r
    if den >= -1e-10 or not np.isfinite(den):
        return 0.0
    o = 0.5 * (l - r) / den
    if not np.isfinite(o):
        return 0.0
    return float(np.clip(o, -0.55, 0.55))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    sa = A - G
    sb = B - G
    a0 = nd.gaussian_filter(sa, 0.75) - nd.gaussian_filter(sa, 4.0)
    b0 = nd.gaussian_filter(sb, 0.75) - nd.gaussian_filter(sb, 4.0)

    # ---- centre-weighted phase-correlation candidates ----
    Yf, Xf = np.mgrid[:n, :n].astype(float)
    cfull = (n - 1) / 2.0
    r2f = (Xf - cfull) ** 2 + (Yf - cfull) ** 2
    wp = np.exp(-r2f / (2.0 * 13.0 ** 2))
    swp = wp.sum() + 1e-12
    aw = wp * (a0 - (wp * a0).sum() / swp)
    bwc = b0 - (wp * b0).sum() / swp
    P = np.conj(np.fft.fft2(aw)) * np.fft.fft2(bwc)
    mag = np.abs(P)
    mm = mag.mean() + 1e-15

    cands = [(0.0, 0.0)]
    for reg in (0.02, 0.15, 0.8, 25.0):
        C = np.fft.fftshift(np.fft.ifft2(P / (mag + reg * mm)).real)
        uu, vv = _peak(C, 10)
        cands.append((float(np.clip(uu, -9.5, 9.5)),
                      float(np.clip(vv, -9.5, 9.5))))

    # ---- global constant-shift ZNCC on an 80x80 context ----
    k0 = (n - 80) // 2
    nc = 80
    ar = a0[k0:k0 + nc, k0:k0 + nc]
    br = b0[k0:k0 + nc, k0:k0 + nc]
    Yr, Xr = np.mgrid[:nc, :nc].astype(float)
    cr = (nc - 1) / 2.0
    wr = np.exp(-((Xr - cr) ** 2 + (Yr - cr) ** 2) / (2.0 * 16.0 ** 2))
    wrf = wr.ravel()
    swr = wrf.sum() + 1e-12
    arf = ar.ravel()
    da = arf - float(np.dot(wrf, arf) / swr)
    norm_a = float(np.dot(wrf, da * da)) + 1e-12
    bsr = nd.spline_filter(br, order=3, mode='nearest')

    best_u, best_v, best_s = 0.0, 0.0, -2.0
    for u, v in cands:
        bw = nd.map_coordinates(bsr, [Yr + v, Xr + u], order=3,
                                prefilter=False, mode='nearest').ravel()
        db = bw - float(np.dot(wrf, bw) / swr)
        vb = float(np.dot(wrf, db * db))
        if vb > 1e-14:
            s = float(np.dot(wrf, da * db)) / np.sqrt(norm_a * vb + 1e-12)
        else:
            s = -1.0
        if s > best_s:
            best_s, best_u, best_v = s, u, v

    u_const, v_const = float(best_u), float(best_v)
    for _ in range(5):
        bw2 = nd.map_coordinates(bsr, [Yr + v_const, Xr + u_const],
                                 order=3, prefilter=False, mode='nearest')
        bwf = bw2.ravel()
        db = bwf - float(np.dot(wrf, bwf) / swr)
        varb = float(np.dot(wrf, db * db))
        if varb <= 1e-14:
            break
        r = db - da
        sc = np.sqrt(float(np.dot(wrf, r * r)) / swr) + 1e-8
        wt = wrf / (1.0 + (r / (2.5 * sc)) ** 2)
        gyw, gxw = np.gradient(bw2)
        gx = gxw.ravel()
        gy = gyw.ravel()
        hxx = float(np.dot(wt, gx * gx)) + 1e-10
        hxy = float(np.dot(wt, gx * gy))
        hyy = float(np.dot(wt, gy * gy)) + 1e-10
        rx = -float(np.dot(wt, gx * r))
        ry = -float(np.dot(wt, gy * r))
        det = hxx * hyy - hxy * hxy
        if abs(det) < 1e-16 or not np.isfinite(det):
            break
        du = (hyy * rx - hxy * ry) / det
        dv = (-hxy * rx + hxx * ry) / det
        step = np.hypot(du, dv)
        if step > 0.6:
            du *= 0.6 / step
            dv *= 0.6 / step
        u_const += du
        v_const += dv
        if abs(du) + abs(dv) < 2e-3:
            break

    # ---- particle-anchored local patch measurements near the centre ----
    mx = nd.maximum_filter(a0, size=3, mode='nearest')
    med = float(np.median(a0))
    sig = 1.4826 * float(np.median(np.abs(a0 - med))) + 1e-9
    rr2 = (Xf - cfull) ** 2 + (Yf - cfull) ** 2
    mask = ((a0 >= mx - 1e-12) & (rr2 <= 20.0 ** 2) &
            (a0 > med + 0.8 * sig))
    cand_xy = np.argwhere(mask)
    if len(cand_xy) == 0:
        return float(u_const), float(v_const)

    det_score = np.array([
        a0[int(y), int(x)] * np.exp(-rr2[int(y), int(x)] / (2.0 * 17.0 ** 2))
        for y, x in cand_xy
    ])
    order = np.argsort(-det_score)[:22]
    cand_xy = cand_xy[order]

    h = 4
    gy0, gx0 = np.mgrid[-h:h + 1, -h:h + 1].astype(float)
    wg = np.exp(-(gx0 * gx0 + gy0 * gy0) / (2.0 * 2.2 ** 2))
    wsum = float(wg.sum()) + 1e-12
    R = 10
    bss = nd.spline_filter(b0, order=3, mode='nearest')

    pts = []
    for yyi, xxi in cand_xy:
        yy, xx = int(yyi), int(xxi)
        ya, yb = yy - h, yy + h + 1
        xa, xb = xx - h, xx + h + 1
        if yb + R >= n or xb + R >= n or ya - R < 0 or xa - R < 0:
            continue
        pa = a0[ya:yb, xa:xb]
        am = float((wg * pa).sum() / wsum)
        da_p = pa - am
        norm_pa = float((wg * da_p * da_p).sum())
        if norm_pa <= 1e-10:
            continue

        ys, xs = ya - R, xa - R
        ye, xe = yb + R, xb + R
        breg = b0[ys:ye, xs:xe]
        K = wg * da_p
        num = signal.correlate2d(breg, K, mode='valid')
        sum1 = signal.correlate2d(breg, wg, mode='valid')
        sum2 = signal.correlate2d(breg * breg, wg, mode='valid')
        varb = np.maximum(sum2 - sum1 * sum1 / wsum, 1e-14)
        S = num / np.sqrt(norm_pa * varb)

        jj, ii = np.unravel_index(np.argmax(S), S.shape)
        s_peak = float(S[jj, ii])
        if not np.isfinite(s_peak) or s_peak < 0.24:
            continue

        if 0 < ii < S.shape[1] - 1:
            ox = _parab_off(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
        else:
            ox = 0.0
        if 0 < jj < S.shape[0] - 1:
            oy = _parab_off(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
        else:
            oy = 0.0

        dx = float(ii - R + ox)
        dy = float(jj - R + oy)
        dx_best, dy_best, score_best = dx, dy, s_peak

        # Subpixel refinement of the local patch correlation.
        Yp = yy + gy0
        Xp = xx + gx0
        for _ in range(2):
            bw = nd.map_coordinates(
                bss, [Yp + dy, Xp + dx], order=3, prefilter=False,
                mode='nearest'
            )
            bm = float((wg * bw).sum() / wsum)
            dbp = bw - bm
            vbp = float((wg * dbp * dbp).sum())
            if vbp <= 1e-12:
                break
            sc = np.sqrt(norm_pa / vbp)
            res = dbp * sc - da_p
            noise = np.sqrt(float((wg * res * res).sum() / wsum)) + 1e-8
            wt = wg / (1.0 + (res / (2.5 * noise)) ** 2)
            ddy, ddx = np.gradient(dbp * sc)
            hxx = float((wt * ddx * ddx).sum()) + 1e-10
            hxy = float((wt * ddx * ddy).sum())
            hyy = float((wt * ddy * ddy).sum()) + 1e-10
            rx = -float((wt * ddx * res).sum())
            ry = -float((wt * ddy * res).sum())
            det = hxx * hyy - hxy * hxy
            if abs(det) < 1e-16 or not np.isfinite(det):
                break
            du = (hyy * rx - hxy * ry) / det
            dv = (-hxy * rx + hxx * ry) / det
            st = np.hypot(du, dv)
            if st > 0.4:
                du *= 0.4 / st
                dv *= 0.4 / st
            dx += du
            dy += dv
            if abs(du) + abs(dv) < 2e-3:
                break

        bw = nd.map_coordinates(
            bss, [Yp + dy, Xp + dx], order=3, prefilter=False, mode='nearest'
        )
        bm = float((wg * bw).sum() / wsum)
        dbp = bw - bm
        vbp = float((wg * dbp * dbp).sum())
        if vbp > 1e-12:
            sfin = float((wg * da_p * dbp).sum()) / np.sqrt(norm_pa * vbp + 1e-12)
        else:
            sfin = -1.0

        if sfin >= score_best - 0.04 and sfin > 0.24:
            dx_best, dy_best, score_best = dx, dy, sfin

        xr = xx - cfull
        yr = yy - cfull
        spatial = np.exp(-(xr * xr + yr * yr) / (2.0 * 14.0 ** 2))
        qual = max(score_best, 0.0) ** 3 * spatial
        if qual > 1e-5:
            pts.append((xr, yr, dx_best, dy_best, qual, score_best))

    if len(pts) < 3:
        return float(u_const), float(v_const)

    pts = np.array(pts, float)
    xs = pts[:, 0]
    ys = pts[:, 1]
    du = pts[:, 2]
    dv = pts[:, 3]
    base_w = pts[:, 4]
    N = len(pts)

    # ---- robust weighted local affine fit, evaluated at the centre ----
    SC = 15.0
    if N >= 6:
        D = np.column_stack([np.ones(N), xs / SC, ys / SC])
        kpar = 3
    else:
        D = np.ones((N, 1))
        kpar = 1

    w = base_w.copy()
    coef_u = np.zeros(kpar)
    coef_v = np.zeros(kpar)
    hmat = None

    for _ in range(4):
        sw = float(w.sum()) + 1e-12
        H = D.T @ (D * w[:, None])
        ridge = np.zeros(kpar)
        ridge[0] = 1e-7 * sw
        if kpar > 1:
            ridge[1:] = 0.035 * sw
        H += np.diag(ridge)
        try:
            coef_u = np.linalg.solve(H, D.T @ (w * du))
            coef_v = np.linalg.solve(H, D.T @ (w * dv))
        except np.linalg.LinAlgError:
            coef_u = np.zeros(kpar)
            coef_v = np.zeros(kpar)
            coef_u[0] = float(np.dot(w, du) / sw)
            coef_v[0] = float(np.dot(w, dv) / sw)
            H = np.eye(kpar)
        ru = du - D @ coef_u
        rv = dv - D @ coef_v
        rn = np.sqrt(ru * ru + rv * rv)
        rscale = float(np.median(rn))
        if rscale < 0.12:
            rscale = 0.12
        rob = 1.0 / (1.0 + (rn / (2.6 * rscale)) ** 2)
        w = base_w * rob
        hmat = H

    u_loc = float(coef_u[0])
    v_loc = float(coef_v[0])

    ru = du - D @ coef_u
    rv = dv - D @ coef_v
    sw = float(w.sum()) + 1e-12
    dof = max(N - kpar, 1)
    su = np.sqrt(float((w * ru * ru).sum()) / dof + 1e-9)
    sv = np.sqrt(float((w * rv * rv).sum()) / dof + 1e-9)
    try:
        Hinv = np.linalg.inv(hmat + np.eye(kpar) * 1e-10)
        se_u = float(su * np.sqrt(max(Hinv[0, 0], 0.0)))
        se_v = float(sv * np.sqrt(max(Hinv[0, 0], 0.0)))
    except np.linalg.LinAlgError:
        se_u = se_v = 9.0

    total_q = float(base_w.sum())
    span = float(np.sqrt(np.mean(xs * xs + ys * ys))) if N > 0 else 0.0
    far = np.hypot(u_loc - u_const, v_loc - v_const)

    valid = (
        np.isfinite(u_loc) and np.isfinite(v_loc) and
        total_q > 0.12 and span > 2.5 and
        se_u < 0.65 and se_v < 0.65 and
        -1.5 < u_loc < 9.2 and -1.5 < v_loc < 9.2
    )
    if N < 5 and far > 1.5:
        valid = False

    if not valid:
        return float(u_const), float(v_const)

    # Mild shrinkage toward the global estimate only when the local fit is noisy.
    se = 0.5 * (se_u + se_v)
    if se > 0.30:
        alpha = min(0.35, (se - 0.30) / 0.70)
        u_loc = (1.0 - alpha) * u_loc + alpha * u_const
        v_loc = (1.0 - alpha) * v_loc + alpha * v_const

    return float(np.clip(u_loc, -10.0, 10.0)), float(np.clip(v_loc, -10.0, 10.0))
