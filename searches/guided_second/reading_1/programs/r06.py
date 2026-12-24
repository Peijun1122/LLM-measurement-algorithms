import numpy as np
from scipy import ndimage as nd

_N = 80
_K = (128 - _N) // 2
_CX = (_N - 1) / 2.0
_CY = (_N - 1) / 2.0


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    return D - float(np.median(D))


def _candidates(DA, DB, X, Y):
    r2 = (X - _CX) ** 2 + (Y - _CY) ** 2
    sw = np.exp(-r2 / (4.0 * 15.0 * 15.0))
    a = DA * sw
    b = DB * sw
    a = a - a.mean()
    b = b - b.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    c = _N // 2
    R = 10
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    mx = nd.maximum_filter(sub, size=3, mode="nearest")
    iy, ix = np.nonzero(sub == mx)
    vals = sub[iy, ix]
    order = np.argsort(vals)[::-1]

    out = []
    for k in order:
        y = int(iy[k])
        x = int(ix[k])
        if y <= 0 or y >= 2 * R or x <= 0 or x >= 2 * R:
            continue
        gy = c - R + y
        gx = c - R + x
        sx = _p3(C[gy, gx - 1], C[gy, gx], C[gy, gx + 1])
        sy = _p3(C[gy - 1, gx], C[gy, gx], C[gy + 1, gx])
        out.append((float(x - R + sx), float(y - R + sy)))
        if len(out) >= 4:
            break

    if not out:
        y, x = np.unravel_index(np.argmax(sub), sub.shape)
        y = int(np.clip(y, 1, 2 * R - 1))
        x = int(np.clip(x, 1, 2 * R - 1))
        out.append((float(x - R), float(y - R)))
    return out


def _central_score(S, u, v, X, Y, wsp):
    xa = X - 0.5 * u
    ya = Y - 0.5 * v
    xb = X + 0.5 * u
    yb = Y + 0.5 * v
    wa = nd.map_coordinates(S, [ya, xa], order=1, mode="nearest")
    wb = nd.map_coordinates(S, [yb, xb], order=1, mode="nearest")
    valid = (
        (xa >= 1.0) & (xa <= _N - 2.0) &
        (ya >= 1.0) & (ya <= _N - 2.0) &
        (xb >= 1.0) & (xb <= _N - 2.0) &
        (yb >= 1.0) & (yb <= _N - 2.0)
    )
    w = wsp * valid.astype(float)
    ws = float(w.sum())
    if ws < 1e-9:
        return -1.0
    ma = float((w * wa).sum() / ws)
    mb = float((w * wb).sum() / ws)
    da = wa - ma
    db = wb - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-14 or vb < 1e-14:
        return -1.0
    cov = float((w * da * db).sum())
    return cov / np.sqrt(va * vb + 1e-18)


def _stage(SA, SB, p, quadratic, blur, sigma, nit, X, Y, x, y, x2, xy, y2):
    if blur > 0.0:
        a = nd.gaussian_filter(SA, blur, mode="nearest")
        b = nd.gaussian_filter(SB, blur, mode="nearest")
    else:
        a = SA
        b = SB

    Sa = nd.spline_filter(a, order=3, mode="nearest")
    Sb = nd.spline_filter(b, order=3, mode="nearest")

    r2 = (X - _CX) ** 2 + (Y - _CY) ** 2
    wsp = np.exp(-r2 / (2.0 * sigma * sigma))
    wsp_max = float(wsp.max())

    p = np.asarray(p, float).copy()
    dim = 12 if quadratic else 6
    v0 = 6 if quadratic else 3

    for it in range(nit):
        if quadratic:
            U = (p[0] + p[1] * x + p[2] * y +
                 p[3] * x2 + p[4] * xy + p[5] * y2)
            V = (p[6] + p[7] * x + p[8] * y +
                 p[9] * x2 + p[10] * xy + p[11] * y2)
        else:
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y

        xa = X - 0.5 * U
        ya = Y - 0.5 * V
        xb = X + 0.5 * U
        yb = Y + 0.5 * V

        wa = nd.map_coordinates(
            Sa, [ya, xa], order=3, mode="nearest", prefilter=False
        )
        wb = nd.map_coordinates(
            Sb, [yb, xb], order=3, mode="nearest", prefilter=False
        )

        valid = (
            (xa >= 1.0) & (xa <= _N - 2.0) &
            (ya >= 1.0) & (ya <= _N - 2.0) &
            (xb >= 1.0) & (xb <= _N - 2.0) &
            (yb >= 1.0) & (yb <= _N - 2.0)
        )
        res = wb - wa
        ctr = valid & (wsp > 0.02 * wsp_max)
        if not np.any(ctr):
            break

        rr0 = res[ctr]
        med = float(np.median(rr0))
        mad = 1.4826 * float(np.median(np.abs(rr0 - med)))
        amp_img = 0.5 * (np.abs(wa[ctr]) + np.abs(wb[ctr]))
        amp = float(np.percentile(amp_img, 95.0))
        sc = max(mad, 0.08 * amp, 1e-6)

        wr = 1.0 / (1.0 + (res / (2.5 * sc)) ** 2)
        w = wsp * valid.astype(float) * wr
        if float(w.sum()) < 1e-12:
            break

        gya, gxa = np.gradient(wa)
        gyb, gxb = np.gradient(wb)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        act = w.ravel() > 1e-8
        if int(act.sum()) < 50:
            break

        wf = w.ravel()[act]
        rf = res.ravel()[act]
        gxf = gx.ravel()[act]
        gyf = gy.ravel()[act]
        xf = x.ravel()[act]
        yf = y.ravel()[act]

        if quadratic:
            x2f = x2.ravel()[act]
            xyf = xy.ravel()[act]
            y2f = y2.ravel()[act]
            M = np.stack(
                [gxf, gxf * xf, gxf * yf,
                 gxf * x2f, gxf * xyf, gxf * y2f,
                 gyf, gyf * xf, gyf * yf,
                 gyf * x2f, gyf * xyf, gyf * y2f],
                axis=-1
            )
        else:
            M = np.stack(
                [gxf, gxf * xf, gxf * yf,
                 gyf, gyf * xf, gyf * yf],
                axis=-1
            )

        H = M.T @ (M * wf[:, None])
        rhs = M.T @ (wf * rf)
        tr = float(np.trace(H))
        if not np.isfinite(tr) or tr < 1e-14:
            break

        reg = np.zeros(dim, float)
        reg[0] = 1e-9 * tr
        reg[v0] = 1e-9 * tr
        if quadratic:
            for j in (1, 2, 7, 8):
                reg[j] = 3e-4 * tr
            for j in (3, 4, 5, 9, 10, 11):
                reg[j] = 1.5e-3 * tr
        else:
            for j in (1, 2, 4, 5):
                reg[j] = 4e-4 * tr
        H = H + np.diag(reg + 1e-12)

        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break

        if quadratic:
            dp[0] = np.clip(dp[0], -1.5, 1.5)
            dp[6] = np.clip(dp[6], -1.5, 1.5)
            for j in (1, 2, 7, 8):
                dp[j] = np.clip(dp[j], -0.6, 0.6)
            for j in (3, 4, 5, 9, 10, 11):
                dp[j] = np.clip(dp[j], -0.5, 0.5)
            change = (dp[0] + dp[6] +
                      0.0825 * (dp[3] + dp[5] + dp[9] + dp[11]))
        else:
            dp[0] = np.clip(dp[0], -1.5, 1.5)
            dp[3] = np.clip(dp[3], -1.5, 1.5)
            for j in (1, 2, 4, 5):
                dp[j] = np.clip(dp[j], -0.6, 0.6)
            change = dp[0] + dp[3]

        p = p + dp
        if it >= 1 and abs(change) < 1.5e-3:
            break

    return p


def estimate(A, B, G):
    A = np.asarray(A, float)[_K:_K + _N, _K:_K + _N]
    B = np.asarray(B, float)[_K:_K + _N, _K:_K + _N]
    G = np.asarray(G, float)[_K:_K + _N, _K:_K + _N]

    DA = _prep(A, G)
    DB = _prep(B, G)

    Y, X = np.mgrid[:_N, :_N].astype(float)
    x = (X - _CX) / 10.0
    y = (Y - _CY) / 10.0
    x2 = x * x
    xy = x * y
    y2 = y * y

    r2 = (X - _CX) ** 2 + (Y - _CY) ** 2
    wsp_score = np.exp(-r2 / (2.0 * 11.0 * 11.0))

    # A single correlation surface is used because the two images have the
    # same background-free particle field; candidate peaks are judged locally.
    cands = _candidates(DA, DB, X, Y)
    best = cands[0]
    best_score = -2.0
    for u0, v0 in cands:
        sc = _central_score(DB, u0, v0, X, Y, wsp_score)
        if sc > best_score:
            best_score = sc
            best = (u0, v0)
    u0, v0 = best

    # Affine warm-up, followed by a regularized quadratic refinement.
    p6 = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    p6 = _stage(
        DA, DB, p6, False, 2.0, 11.0, 3,
        X, Y, x, y, x2, xy, y2
    )
    p6 = _stage(
        DA, DB, p6, False, 0.8, 10.5, 3,
        X, Y, x, y, x2, xy, y2
    )

    p12 = np.array(
        [p6[0], p6[1], p6[2], 0.0, 0.0, 0.0,
         p6[3], p6[4], p6[5], 0.0, 0.0, 0.0],
        float
    )
    p12 = _stage(
        DA, DB, p12, True, 0.0, 10.5, 5,
        X, Y, x, y, x2, xy, y2
    )

    # Mean over the central symmetric 10x10 block: mean(x^2)=8.25/100.
    c2 = 0.0825
    u = float(p12[0] + c2 * (p12[3] + p12[5]))
    v = float(p12[6] + c2 * (p12[9] + p12[11]))
    return u, v
