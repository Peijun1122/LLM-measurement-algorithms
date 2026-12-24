import numpy as np
from scipy import ndimage as nd


def _quad_peak(l, c, r):
    d = l - 2.0 * c + r
    if abs(d) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _corr_candidates(C, c0, R=10, max_n=2):
    sub = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    m = sub.shape[0]
    mx = nd.maximum_filter(sub, size=3)
    pos = np.argwhere((sub == mx) & (sub > -np.inf))
    vals = []
    for i, j in pos:
        if 1 <= i < m - 1 and 1 <= j < m - 1:
            vals.append((float(sub[i, j]), int(i), int(j)))
    vals.sort(reverse=True)
    if not vals:
        i, j = np.unravel_index(np.argmax(sub), sub.shape)
        vals = [(float(sub[i, j]), int(i), int(j))]

    out = []
    v0 = vals[0][0]
    for val, i, j in vals:
        if out and val < 0.45 * v0:
            break
        gi = c0 - R + i
        gj = c0 - R + j
        if len(out) > 0 and abs(gi - c0) + abs(gj - c0) < 1:
            continue
        dy = gi + _quad_peak(C[gi - 1, gj], C[gi, gj], C[gi + 1, gj]) - c0
        dx = gj + _quad_peak(C[gi, gj - 1], C[gi, gj], C[gi, gj + 1]) - c0
        ok = True
        for uu, vv in out:
            if (dx - uu) ** 2 + (dy - vv) ** 2 < 2.2 ** 2:
                ok = False
                break
        if ok:
            out.append((float(dx), float(dy)))
            if len(out) >= max_n:
                break
    if not out:
        out = [(0.0, 0.0)]
    return out


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    h = 96
    k = (A.shape[0] - h) // 2
    ar = (A - G)[k:k + h, k:k + h].copy()
    br = (B - G)[k:k + h, k:k + h].copy()

    ar -= ar.mean()
    br -= br.mean()
    scale = np.sqrt(0.5 * (np.mean(ar * ar) + np.mean(br * br)))
    if scale > 1e-12:
        ar /= scale
        br /= scale

    Yg, Xg = np.mgrid[:h, :h].astype(float)
    c0f = (h - 1) / 2.0
    xrel = Xg - c0f
    yrel = Yg - c0f
    rr2 = xrel * xrel + yrel * yrel

    # Wide tapered FFT correlation for one or two candidate coarse shifts.
    asm = nd.gaussian_filter(ar, 1.2)
    bsm = nd.gaussian_filter(br, 1.2)
    wi = np.exp(-rr2 / (2.0 * 20.0 ** 2))
    sw = wi.sum() + 1e-12
    aw = (asm - (asm * wi).sum() / sw) * wi
    bw = (bsm - (bsm * wi).sum() / sw) * wi
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real
    )
    c0 = h // 2
    candidates = _corr_candidates(C, c0, R=10, max_n=2)

    # Fixed quadratic basis, normalised by roughly the local correlation scale.
    S = 12.0
    tx = (xrel / S).ravel()
    ty = (yrel / S).ravel()
    basis = np.stack(
        [np.ones_like(tx), tx, ty, tx * tx, tx * ty, ty * ty], axis=1
    )
    Npix = h * h

    def run_stage(p, sg, sigma, iters, cquad, crob):
        Ast = nd.gaussian_filter(ar, sg) if sg > 0 else ar.copy()
        Bst = nd.gaussian_filter(br, sg) if sg > 0 else br.copy()
        Ay, Ax = np.gradient(Ast)
        By, Bx = np.gradient(Bst)

        Bs = nd.spline_filter(Bst, order=3, mode='nearest')
        Bxs = nd.spline_filter(Bx, order=3, mode='nearest')
        Bys = nd.spline_filter(By, order=3, mode='nearest')

        w0 = np.exp(-rr2 / (2.0 * sigma * sigma)).ravel()
        p = np.array(p, dtype=float, copy=True)

        for _ in range(iters):
            pu = p[:6]
            pv = p[6:12]
            U = (basis @ pu).reshape(h, h)
            V = (basis @ pv).reshape(h, h)

            rows = Yg + V
            cols = Xg + U
            valid = (rows >= 0.0) & (rows <= h - 1.0) & (cols >= 0.0) & (cols <= h - 1.0)

            Bw = nd.map_coordinates(
                Bs, [rows, cols], order=3, mode='nearest', prefilter=False
            )
            Bxw = nd.map_coordinates(
                Bxs, [rows, cols], order=3, mode='nearest', prefilter=False
            )
            Byw = nd.map_coordinates(
                Bys, [rows, cols], order=3, mode='nearest', prefilter=False
            )

            resid = Bw - Ast
            wbase = w0 * valid.ravel()
            sw = wbase.sum() + 1e-12
            sc = np.sqrt((wbase.ravel() * resid.ravel() ** 2).sum() / sw)
            sc = max(float(sc), 0.02)

            robust = 1.0 / (1.0 + (resid / (crob * sc)) ** 2)
            w = (wbase.reshape(h, h) * robust).ravel()

            gx = 0.5 * (Ax + Bxw)
            gy = 0.5 * (Ay + Byw)

            J = np.empty((Npix, 12), dtype=float)
            J[:, :6] = basis * gx.ravel()[:, None]
            J[:, 6:] = basis * gy.ravel()[:, None]

            Jw = J * w[:, None]
            H = J.T @ Jw
            rhs = J.T @ (w * resid.ravel())

            hbase = float(np.trace(H)) / 12.0 + 1e-15
            pen = np.empty(12, dtype=float)
            pen[[0, 6]] = 1e-6 * hbase
            pen[[1, 2, 7, 8]] = 1e-3 * hbase
            pen[[3, 4, 5, 9, 10, 11]] = cquad * hbase

            try:
                dp = -np.linalg.solve(H + np.diag(pen), rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H + np.diag(pen), rhs, rcond=None)[0]

            dp[[0, 6]] = np.clip(dp[[0, 6]], -2.0, 2.0)
            dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.7, 0.7)
            dp[[3, 4, 5, 9, 10, 11]] = np.clip(
                dp[[3, 4, 5, 9, 10, 11]], -0.35, 0.35
            )
            p += dp

            if (np.max(np.abs(dp[[0, 6]])) < 1e-3 and
                    np.max(np.abs(dp[[1, 2, 7, 8]])) < 2e-3):
                break
        return p

    def candidate_score(p):
        Ast = nd.gaussian_filter(ar, 0.9)
        Bst = nd.gaussian_filter(br, 0.9)
        Bs = nd.spline_filter(Bst, order=3, mode='nearest')
        U = (basis @ p[:6]).reshape(h, h)
        V = (basis @ p[6:12]).reshape(h, h)
        rows = Yg + V
        cols = Xg + U
        valid = (rows >= 0.0) & (rows <= h - 1.0) & (cols >= 0.0) & (cols <= h - 1.0)
        Bw = nd.map_coordinates(
            Bs, [rows, cols], order=3, mode='nearest', prefilter=False
        )
        resid = Bw - Ast
        wscore = np.exp(-rr2 / (2.0 * 10.0 ** 2)) * valid
        den = wscore.sum() + 1e-12
        return float((wscore * np.log1p((resid / 0.12) ** 2)).sum() / den)

    # Coarse stage for each candidate, choose the one aligning best near centre.
    coarse = []
    for dx, dy in candidates:
        p = np.zeros(12, dtype=float)
        p[0] = dx
        p[6] = dy
        p = run_stage(p, sg=1.5, sigma=18.0, iters=5, cquad=0.20, crob=2.2)
        coarse.append(p)

    if len(coarse) == 1:
        pbest = coarse[0]
    else:
        s0 = candidate_score(coarse[0])
        s1 = candidate_score(coarse[1])
        pbest = coarse[0] if s0 <= s1 else coarse[1]

    # Refine with decreasing smoothing and spatial support.
    pbest = run_stage(pbest, sg=0.85, sigma=14.0, iters=6, cquad=0.03, crob=1.8)
    pbest = run_stage(pbest, sg=0.45, sigma=11.0, iters=6, cquad=0.04, crob=1.5)

    # Mean of the quadratic field over the central 10 x 10 pixels.
    m2 = 8.25 / (S * S)
    u = pbest[0] + (pbest[3] + pbest[5]) * m2
    v = pbest[6] + (pbest[9] + pbest[11]) * m2
    return float(u), float(v)
