import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    r = np.asarray(I, float) - np.asarray(G, float)
    return nd.gaussian_filter(r, 0.8) - nd.gaussian_filter(r, 2.4)


def _axis_off(l, c, r):
    use = (l > 0) & (c > 0) & (r > 0)
    L = np.where(use, np.log(np.maximum(l, 1e-12)), l)
    C = np.where(use, np.log(np.maximum(c, 1e-12)), c)
    R = np.where(use, np.log(np.maximum(r, 1e-12)), r)
    den = L - 2.0 * C + R
    out = np.zeros_like(den, dtype=float)
    ok = den < -1e-12
    out[ok] = 0.5 * (L[ok] - R[ok]) / den[ok]
    return np.clip(out, -0.5, 0.5)


def _par3(a, b, c):
    den = a - 2.0 * b + c
    if den < -1e-12:
        return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return 0.0


def _detect(P):
    n = P.shape[0]
    med = float(np.median(P))
    sig = 1.4826 * float(np.median(np.abs(P - med)))
    if sig < 1e-9:
        sig = float(np.std(P)) + 1e-9
    loc = nd.maximum_filter(P, size=3, mode='nearest')

    ys = xs = None
    for k in (1.75, 0.9):
        thr = med + k * sig
        m = (P == loc) & (P > thr)
        m[0, :] = False
        m[-1, :] = False
        m[:, 0] = False
        m[:, -1] = False
        yy, xx = np.nonzero(m)
        if yy.size > 0:
            rr2 = (xx - 63.5) ** 2 + (yy - 63.5) ** 2
            keep = rr2 <= 36.0 ** 2
            yy, xx = yy[keep], xx[keep]
            if yy.size >= 6:
                ys, xs = yy, xx
                break
    if ys is None or ys.size == 0:
        return (np.empty(0), np.empty(0), np.empty(0))

    if ys.size > 1100:
        amp0 = P[ys, xs]
        order = np.argsort(amp0, kind='mergesort')[-1100:]
        ys, xs = ys[order], xs[order]

    c = P[ys, xs]
    l = P[ys, xs - 1]
    r = P[ys, xs + 1]
    d = P[ys - 1, xs]
    u = P[ys + 1, xs]

    dx = _axis_off(l, c, r)
    dy = _axis_off(d, c, u)
    xr = xs.astype(float) + dx - 63.5
    yr = ys.astype(float) + dy - 63.5
    amp = c.astype(float)
    return xr, yr, amp


def _corr_one(a, b, W):
    n = a.shape[0]
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a * W)) * np.fft.fft2(b)).real
    )
    R = 10
    c = n // 2
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    y = c - R + iy
    x = c - R + ix
    sx = _par3(C[y, x - 1], C[y, x], C[y, x + 1]) if 0 < x < n - 1 else 0.0
    sy = _par3(C[y - 1, x], C[y, x], C[y + 1, x]) if 0 < y < n - 1 else 0.0
    return float(x - c + sx), float(y - c + sy)


def _fallback(PA, PB):
    n = PA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    W = np.exp(-((X - 63.5) ** 2 + (Y - 63.5) ** 2) / (2.0 * 24.0 ** 2))
    uf, vf = _corr_one(PA, PB, W)
    ur, vr = _corr_one(PB, PA, W)
    return 0.5 * (uf - ur), 0.5 * (vf - vr)


def _local_fit(xm, ym, ux, uy, base):
    n = ux.size
    if n == 0:
        return np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])

    if n < 4:
        w = base.copy()
        cu = cv = 0.0
        for _ in range(2):
            sw = float(w.sum()) + 1e-12
            cu = float((w * ux).sum() / sw)
            cv = float((w * uy).sum() / sw)
            rn = np.hypot(ux - cu, uy - cv)
            sc = max(0.06, 1.4826 * float(np.median(rn)))
            w = base * np.minimum(1.0, 2.0 * sc / np.maximum(rn, 1e-9))
        return np.array([cu, 0.0, 0.0]), np.array([cv, 0.0, 0.0])

    D = np.column_stack([np.ones(n), xm / 15.0, ym / 15.0])
    w = base.copy()
    cu = np.zeros(3)
    cv = np.zeros(3)
    for _ in range(3):
        sw = float(w.sum()) + 1e-12
        H = D.T @ (D * w[:, None])
        H[0, 0] += 1e-9 * sw
        H[1, 1] += 1.5e-3 * sw
        H[2, 2] += 1.5e-3 * sw
        try:
            cu = np.linalg.solve(H, D.T @ (w * ux))
            cv = np.linalg.solve(H, D.T @ (w * uy))
        except np.linalg.LinAlgError:
            cu = np.linalg.lstsq(H, D.T @ (w * ux), rcond=None)[0]
            cv = np.linalg.lstsq(H, D.T @ (w * uy), rcond=None)[0]
        ru = ux - D @ cu
        rv = uy - D @ cv
        rn = np.hypot(ru, rv)
        sc = max(0.06, 1.4826 * float(np.median(rn)))
        w = base * np.minimum(1.0, 2.0 * sc / np.maximum(rn, 1e-9))

    cu[0] = np.clip(cu[0], -9.0, 9.0)
    cv[0] = np.clip(cv[0], -9.0, 9.0)
    cu[1:] = np.clip(cu[1:], -15.0, 15.0)
    cv[1:] = np.clip(cv[1:], -15.0, 15.0)
    return cu, cv


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    ax, ay, aa = _detect(PA)
    bx, by, ba = _detect(PB)

    if ax.size < 2 or bx.size < 2:
        return _fallback(PA, PB)

    ra2 = ax * ax + ay * ay
    rb2 = bx * bx + by * by
    ka = ra2 <= 35.5 ** 2
    kb = rb2 <= 35.5 ** 2
    ax, ay, aa = ax[ka], ay[ka], aa[ka]
    bx, by, ba = bx[kb], by[kb], ba[kb]

    if ax.size < 2 or bx.size < 2:
        return _fallback(PA, PB)

    ma = float(np.median(np.abs(aa))) + 1e-9
    mb = float(np.median(np.abs(ba))) + 1e-9
    awA = np.clip(np.sqrt(np.maximum(aa, 0.0) / ma), 0.25, 2.5)
    awB = np.clip(np.sqrt(np.maximum(ba, 0.0) / mb), 0.25, 2.5)

    dx = bx[None, :] - ax[:, None]
    dy = by[None, :] - ay[:, None]
    mx = 0.5 * (ax[:, None] + bx[None, :])
    my = 0.5 * (ay[:, None] + by[None, :])
    d2 = dx * dx + dy * dy
    rmid2 = mx * mx + my * my

    valid = (np.abs(dx) <= 8.9) & (np.abs(dy) <= 8.9)
    valid &= (d2 <= 9.5 ** 2) & (rmid2 <= 29.0 ** 2)

    spa = np.exp(-rmid2 / (2.0 * 13.5 ** 2))
    ampw = np.minimum(awA[:, None] * awB[None, :], 4.0)
    base = spa * ampw

    hv = valid & (rmid2 <= 26.0 ** 2) & (np.abs(dx) <= 8.6) & (np.abs(dy) <= 8.6)
    nh = int(np.count_nonzero(hv))

    if nh >= 5:
        step = 0.25
        N = 71
        c0 = 8.75
        H = np.zeros((N, N), float)
        ib = np.rint((dx[hv] + c0) / step).astype(np.int32)
        jb = np.rint((dy[hv] + c0) / step).astype(np.int32)
        np.add.at(H, (ib, jb), base[hv])
        H = nd.gaussian_filter(H, 1.2)
        i, j = np.unravel_index(np.argmax(H), H.shape)
        du = _par3(H[i - 1, j], H[i, j], H[i + 1, j]) if 0 < i < N - 1 else 0.0
        dv = _par3(H[i, j - 1], H[i, j], H[i, j + 1]) if 0 < j < N - 1 else 0.0
        u0 = (float(i - 35) + du) * step
        v0 = (float(j - 35) + dv) * step
        if H[i, j] <= 1e-12:
            u0, v0 = _fallback(PA, PB)
    else:
        u0, v0 = _fallback(PA, PB)

    cu = np.array([np.clip(u0, -9.0, 9.0), 0.0, 0.0])
    cv = np.array([np.clip(v0, -9.0, 9.0), 0.0, 0.0])

    mxn = mx / 15.0
    myn = my / 15.0
    na = ax.size

    for gate in (2.4, 1.5, 0.95, 0.68):
        up = cu[0] + cu[1] * mxn + cu[2] * myn
        vp = cv[0] + cv[1] * mxn + cv[2] * myn
        cost = np.hypot(dx - up, dy - vp)
        cost[~valid] = 1e6

        j1 = np.argmin(cost, axis=1)
        i2 = np.argmin(cost, axis=0)
        ii = np.arange(na)
        good = (i2[j1] == ii) & valid[ii, j1] & (cost[ii, j1] < gate)
        ii = ii[good]
        jj = j1[good]
        if ii.size == 0:
            continue

        xm = mx[ii, jj]
        ym = my[ii, jj]
        ux = dx[ii, jj]
        uy = dy[ii, jj]
        wb = base[ii, jj]
        if float(wb.sum()) <= 1e-12:
            continue
        cu_new, cv_new = _local_fit(xm, ym, ux, uy, wb)
        cu, cv = cu_new, cv_new

    return float(np.clip(cu[0], -9.0, 9.0)), float(np.clip(cv[0], -9.0, 9.0))
