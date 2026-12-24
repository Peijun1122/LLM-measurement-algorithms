import numpy as np
from scipy import ndimage as nd

_FULL = 128
_N = 56
_K = (_FULL - _N) // 2
_C = (_N - 1) / 2.0

_Y, _X = np.mgrid[:_N, :_N].astype(float)
_R2 = (_X - _C) ** 2 + (_Y - _C) ** 2
_xn = (_X - _C) / 10.0
_yn = (_Y - _C) / 10.0

_P1 = (np.ones_like(_X), _xn, _yn)
_P2 = _P1 + (_xn * _xn, _xn * _yn, _yn * _yn)

_SL = slice(7, 49)
_XS = _X[_SL, _SL]
_YS = _Y[_SL, _SL]
_RS2 = (_XS - _C) ** 2 + (_YS - _C) ** 2


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= float(np.median(D))
    # Remove fixed illumination residue, then lightly matched-filter noise.
    D = D - nd.gaussian_filter(D, 5.5, mode="nearest")
    D = nd.gaussian_filter(D, 0.45, mode="nearest")
    D -= float(np.median(D))
    return D


def _peaks(SA, SB, sigw, maxn=3):
    sw = np.exp(-_R2 / (4.0 * sigw * sigw))
    a = SA * sw
    b = SB * sw
    a = a - a.mean()
    b = b - b.mean()

    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    c = _N // 2
    R = 9
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    mx = nd.maximum_filter(sub, size=3, mode="nearest")
    iy, ix = np.nonzero(sub == mx)
    if len(iy) == 0:
        return [(0.0, 0.0)]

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
        if len(out) >= maxn:
            break
    if not out:
        out.append((0.0, 0.0))
    return out


def _ncc(SA, SB, u, v, sigw):
    xa = _XS - 0.5 * u
    ya = _YS - 0.5 * v
    xb = _XS + 0.5 * u
    yb = _YS + 0.5 * v

    valid = (
        (xa >= 1.0) & (xa <= _N - 2.0) &
        (ya >= 1.0) & (ya <= _N - 2.0) &
        (xb >= 1.0) & (xb <= _N - 2.0) &
        (yb >= 1.0) & (yb <= _N - 2.0)
    )
    w = np.exp(-_RS2 / (2.0 * sigw * sigw)) * valid.astype(float)
    ws = float(w.sum())
    if ws < 1e-9:
        return -2.0

    wa = nd.map_coordinates(SA, [ya, xa], order=1, mode="nearest")
    wb = nd.map_coordinates(SB, [yb, xb], order=1, mode="nearest")

    ma = float((w * wa).sum() / ws)
    mb = float((w * wb).sum() / ws)
    da = wa - ma
    db = wb - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-14 or vb < 1e-14:
        return -2.0
    cov = float((w * da * db).sum())
    return cov / np.sqrt(va * vb + 1e-18)


def _poly_stage(SA, SB, cu, cv, blur, nit, sig_pos,
                robk, afloor, step, quadratic):
    if blur > 0.0:
        a = nd.gaussian_filter(SA, blur, mode="nearest")
        b = nd.gaussian_filter(SB, blur, mode="nearest")
    else:
        a = SA
        b = SB

    SAf = nd.spline_filter(a, order=3, mode="nearest")
    SBf = nd.spline_filter(b, order=3, mode="nearest")
    wpos = np.exp(-_R2 / (2.0 * sig_pos * sig_pos))
    wmax = float(wpos.max())

    kcoef = 6 if quadratic else 3
    phis = _P2 if quadratic else _P1

    cu = np.asarray(cu, float).copy()
    cv = np.asarray(cv, float).copy()

    for it in range(nit):
        U = cu[0] + cu[1] * _xn + cu[2] * _yn
        V = cv[0] + cv[1] * _xn + cv[2] * _yn
        if quadratic:
            U = U + cu[3] * _xn * _xn + cu[4] * _xn * _yn + cu[5] * _yn * _yn
            V = V + cv[3] * _xn * _xn + cv[4] * _xn * _yn + cv[5] * _yn * _yn

        xa = _X - 0.5 * U
        ya = _Y - 0.5 * V
        xb = _X + 0.5 * U
        yb = _Y + 0.5 * V

        wa = nd.map_coordinates(
            SAf, [ya, xa], order=3, mode="nearest", prefilter=False
        )
        wb = nd.map_coordinates(
            SBf, [yb, xb], order=3, mode="nearest", prefilter=False
        )

        valid = (
            (xa >= 1.0) & (xa <= _N - 2.0) &
            (ya >= 1.0) & (ya <= _N - 2.0) &
            (xb >= 1.0) & (xb <= _N - 2.0) &
            (yb >= 1.0) & (yb <= _N - 2.0)
        )
        loc = valid & (wpos > 0.03 * wmax)
        if int(loc.sum()) < 120:
            loc = valid
        if int(loc.sum()) < 80:
            break

        res = wb - wa
        med = float(np.median(res[loc]))
        res = res - med

        amp_arr = 0.5 * (np.abs(wa[loc]) + np.abs(wb[loc]))
        amp = float(np.percentile(amp_arr, 95.0))
        if not np.isfinite(amp) or amp < 1e-9:
            break

        rr = res[loc]
        rr_med = float(np.median(rr))
        mad = 1.4826 * float(np.median(np.abs(rr - rr_med)))
        sc = max(mad, afloor * amp, 1e-7)
        wr = 1.0 / (1.0 + (res / (robk * sc)) ** 2)

        sel = valid & (wpos > 0.015 * wmax)
        if int(sel.sum()) < 80:
            break

        gya, gxa = np.gradient(wa)
        gyb, gxb = np.gradient(wb)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        gxs = gx[sel]
        gys = gy[sel]
        rs = res[sel]
        ws = wpos[sel] * wr[sel]

        cols = []
        for p in phis:
            ps = p[sel]
            cols.append(gxs * ps)
        for p in phis:
            ps = p[sel]
            cols.append(gys * ps)
        J = np.stack(cols, axis=1)

        H = J.T @ (J * ws[:, None])
        rhs = J.T @ (ws * rs)

        tr = float(np.trace(H))
        if not np.isfinite(tr) or tr < 1e-14:
            break

        if quadratic:
            rel = np.array(
                [1e-9, 3e-4, 3e-4, 8e-3, 8e-3, 8e-3], float
            )
        else:
            rel = np.array([1e-9, 3e-4, 3e-4], float)
        H = H + np.diag(np.concatenate([rel, rel]) * tr + 1e-15)

        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break

        dp[0] = np.clip(dp[0], -1.5, 1.5)
        dp[kcoef] = np.clip(dp[kcoef], -1.5, 1.5)
        for j in range(1, kcoef):
            lim = 0.75 if j < 3 else 0.22
            dp[j] = np.clip(dp[j], -lim, lim)
            dp[kcoef + j] = np.clip(dp[kcoef + j], -lim, lim)

        cu += step * dp[:kcoef]
        cv += step * dp[kcoef:]

        # Keep the low-order field physically reasonable.
        cu[0] = np.clip(cu[0], -10.0, 10.0)
        cv[0] = np.clip(cv[0], -10.0, 10.0)
        if kcoef >= 3:
            cu[1:3] = np.clip(cu[1:3], -5.0, 5.0)
            cv[1:3] = np.clip(cv[1:3], -5.0, 5.0)
        if quadratic:
            cu[3:6] = np.clip(cu[3:6], -2.5, 2.5)
            cv[3:6] = np.clip(cv[3:6], -2.5, 2.5)

        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            break

        central_chg = abs(step * dp[0]) + abs(step * dp[kcoef])
        other = float(np.sum(np.abs(dp[1:kcoef])) +
                      np.sum(np.abs(dp[kcoef + 1:])))
        if it >= 1 and central_chg + 0.25 * other < 4.0e-3:
            break

    return cu, cv


def estimate(A, B, G):
    A = np.asarray(A, float)[_K:_K + _N, _K:_K + _N]
    B = np.asarray(B, float)[_K:_K + _N, _K:_K + _N]
    G = np.asarray(G, float)[_K:_K + _N, _K:_K + _N]

    SA = _prep(A, G)
    SB = _prep(B, G)

    cands = []
    for sig in (8.5, 14.0, 22.0):
        for u, v in _peaks(SA, SB, sig, maxn=3):
            ok = True
            for uu, vv in cands:
                if (u - uu) ** 2 + (v - vv) ** 2 < 1.5 ** 2:
                    ok = False
                    break
            if ok:
                cands.append((u, v))
    if not cands:
        cands = [(0.0, 0.0)]

    best = cands[0]
    best_score = -1e9
    for u, v in cands:
        s1 = _ncc(SA, SB, u, v, 7.0)
        s2 = _ncc(SA, SB, u, v, 11.0)
        score = 0.62 * s1 + 0.38 * s2
        if score > best_score:
            best_score = score
            best = (u, v)

    u0, v0 = best
    cu = np.array([u0, 0.0, 0.0], float)
    cv = np.array([v0, 0.0, 0.0], float)

    # First establish local translation/shear with a central affine fit.
    cu, cv = _poly_stage(
        SA, SB, cu, cv, 2.0, 3, 14.0, 4.0, 0.12, 0.80, False
    )
    cu, cv = _poly_stage(
        SA, SB, cu, cv, 0.80, 3, 12.0, 3.2, 0.075, 0.90, False
    )

    cu = np.concatenate([cu, np.zeros(3)])
    cv = np.concatenate([cv, np.zeros(3)])

    # Local curvature/vorticity is represented by a strongly regularised
    # quadratic Taylor field around the measurement point.
    cu, cv = _poly_stage(
        SA, SB, cu, cv, 1.0, 3, 11.5, 3.2, 0.070, 0.85, True
    )
    cu, cv = _poly_stage(
        SA, SB, cu, cv, 0.30, 3, 10.5, 3.0, 0.058, 0.90, True
    )
    cu, cv = _poly_stage(
        SA, SB, cu, cv, 0.0, 4, 10.0, 2.8, 0.050, 0.90, True
    )

    # Analytic mean over the central 10x10 block: mean(x^2)=8.25/100,
    # while mean(x)=mean(y)=mean(xy)=0 by symmetry.
    q = 8.25 / 100.0
    u = float(cu[0] + (cu[3] + cu[5]) * q)
    v = float(cv[0] + (cv[3] + cv[5]) * q)
    return u, v
