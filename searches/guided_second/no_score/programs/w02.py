import numpy as np
from scipy import ndimage as nd


def _warp(p, bspl, X, Y, xr, yr, quad):
    if quad:
        U = p[0] + p[1]*xr + p[2]*yr + p[6]*xr*xr + p[7]*xr*yr + p[8]*yr*yr
        V = p[3] + p[4]*xr + p[5]*yr + p[9]*xr*xr + p[10]*xr*yr + p[11]*yr*yr
    else:
        U = p[0] + p[1]*xr + p[2]*yr
        V = p[3] + p[4]*xr + p[5]*yr
    yy = Y + V
    xx = X + U
    bw = nd.map_coordinates(bspl, [yy, xx], order=3, prefilter=False, mode='nearest')
    valid = (yy >= 0) & (yy <= 127) & (xx >= 0) & (xx <= 127)
    return bw, valid


def _refine(p, aa, ax, ay, bspl, w0, X, Y, xr, yr, iters, quad):
    x2 = xr * xr
    xy = xr * yr
    y2 = yr * yr
    for _ in range(iters):
        bw, valid = _warp(p, bspl, X, Y, xr, yr, quad)
        gyb, gxb = np.gradient(bw)
        gx = 0.5 * (ax + gxb)
        gy = 0.5 * (ay + gyb)
        r = bw - aa

        wm = w0 * valid
        ws = wm.sum() + 1e-12
        sc = np.sqrt((wm * r * r).sum() / ws) + 1e-9
        ww = wm / (1.0 + (r / (2.2 * sc)) ** 2)

        if quad:
            J = np.stack([
                gx, gx*xr, gx*yr, gy, gy*xr, gy*yr,
                gx*x2, gx*xy, gx*y2, gy*x2, gy*xy, gy*y2
            ], axis=-1).reshape(-1, 12)
            nc = 12
        else:
            J = np.stack([
                gx, gx*xr, gx*yr, gy, gy*xr, gy*yr
            ], axis=-1).reshape(-1, 6)
            nc = 6

        wv = ww.ravel()
        rv = r.ravel()
        H = J.T @ (J * wv[:, None])
        rhs = J.T @ (wv * rv)
        tr = np.trace(H)
        H[np.diag_indices_from(H)] += 1e-5 * tr + 1e-12
        if quad:
            base = np.trace(H[:6, :6]) / 6.0 + 1e-12
            pen = 1e-2 * base
            idx = np.arange(6, 12)
            H[idx, idx] += pen

        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]

        if quad:
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[3] = np.clip(dp[3], -1.2, 1.2)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.6, 0.6)
            dp[6:12] = np.clip(dp[6:12], -0.4, 0.4)
        else:
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[3] = np.clip(dp[3], -1.2, 1.2)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.6, 0.6)

        p[:nc] += dp
        if np.max(np.abs(dp)) < 5e-4:
            break
    return p


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    # remove static camera-side scene and residual broad illumination
    a = A - G
    b = B - G
    a -= nd.gaussian_filter(a, 6.0)
    b -= nd.gaussian_filter(b, 6.0)
    a -= a.mean()
    b -= b.mean()
    scale = 0.5 * (np.sqrt(np.mean(a*a)) + np.sqrt(np.mean(b*b))) + 1e-9
    a /= scale
    b /= scale

    n = a.shape[0]
    cy, cx = np.mgrid[0:n, 0:n].astype(float)
    c = (n - 1) * 0.5
    rr = (cx - c) ** 2 + (cy - c) ** 2

    # centre-weighted cross-correlation for initial branches
    wc = np.exp(-rr / (2.0 * 24.0 * 24.0))
    ac = nd.gaussian_filter(a, 1.0)
    bc = nd.gaussian_filter(b, 1.0)
    F = np.conj(np.fft.fft2(ac * wc)) * np.fft.fft2(bc * wc)
    C = np.fft.fftshift(np.fft.ifft2(F).real)

    R = 10
    mid = n // 2
    S = C[mid-R:mid+R+1, mid-R:mid+R+1].copy()
    tmp = S.copy()
    cands = []
    vmax = None
    for k in range(2):
        j, i = np.unravel_index(np.argmax(tmp), tmp.shape)
        val = tmp[j, i]
        if k == 0:
            vmax = val
        elif vmax <= 0 or val < 0.28 * vmax:
            break
        cands.append((i - R, j - R))
        y0, y1 = max(0, j-3), min(tmp.shape[0], j+4)
        x0, x1 = max(0, i-3), min(tmp.shape[1], i+4)
        tmp[y0:y1, x0:x1] = -np.inf

    if not np.isfinite(cands[0][0]):
        cands = [(0, 0)]

    lo = n // 2 - 40
    hi = lo + 80
    Y, X = np.mgrid[lo:hi, lo:hi].astype(float)
    xr = (X - c) / 10.0
    yr = (Y - c) / 10.0
    r2r = (X - c) ** 2 + (Y - c) ** 2

    states = []
    for u0, v0 in cands:
        states.append(np.array([
            float(u0), 0.0, 0.0, float(v0), 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ], float))

    scales = ((1.6, 20.0, 4), (0.8, 16.0, 4), (0.4, 14.0, 3))
    last = None
    for sg, ss, it in scales:
        af = nd.gaussian_filter(a, sg)
        bf = nd.gaussian_filter(b, sg)
        aa = af[lo:hi, lo:hi]
        ay, ax = np.gradient(aa)
        bspl = nd.spline_filter(bf, order=3, mode='nearest')
        w0 = np.exp(-r2r / (2.0 * ss * ss))

        for k in range(len(states)):
            states[k] = _refine(states[k], aa, ax, ay, bspl, w0,
                                X, Y, xr, yr, it, False)
        last = (aa, ax, ay, bspl, w0)

    aa, ax, ay, bspl, w0 = last

    # choose the branch matching the centre neighbourhood
    if len(states) > 1:
        scores = []
        for p in states:
            bw, valid = _warp(p, bspl, X, Y, xr, yr, False)
            w = w0 * valid
            sw = w.sum() + 1e-12
            ma = (w * aa).sum() / sw
            mb = (w * bw).sum() / sw
            da = aa - ma
            db = bw - mb
            num = (w * da * db).sum()
            den = np.sqrt((w * da * da).sum() * (w * db * db).sum()) + 1e-12
            s = num / den
            scores.append(s if np.isfinite(s) else -2.0)
        best = states[int(np.argmax(scores))]
    else:
        best = states[0]

    # quadratic refinement for curvature, then average over central 10x10
    best = _refine(best, aa, ax, ay, bspl, w0, X, Y, xr, yr, 5, True)

    var10_scaled = 8.25 / 100.0
    u = best[0] + var10_scaled * (best[6] + best[8])
    v = best[3] + var10_scaled * (best[9] + best[11])

    if not np.isfinite(u) or not np.isfinite(v):
        u, v = cands[0]

    u = float(np.clip(u, -9.0, 9.0))
    v = float(np.clip(v, -9.0, 9.0))
    return u, v
