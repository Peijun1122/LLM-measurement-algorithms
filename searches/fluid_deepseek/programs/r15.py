import numpy as np
from scipy import ndimage as nd

N = 64
C = 31.5
RSEARCH = 18

YY, XX = np.mgrid[:N, :N].astype(float)
DX = XX - C
DY = YY - C
R2 = DX * DX + DY * DY
Q = np.maximum(np.abs(DX), np.abs(DY))

SEL = Q <= 12.0
SEL8 = Q <= 8.0
SEL5 = Q <= 5.0

YS = YY[SEL]; XS = XX[SEL]
XN = DX[SEL] / 10.0; YN = DY[SEL] / 10.0
R2S = R2[SEL]
W1S = np.exp(-R2S / (2.0 * 8.0 ** 2))

YS8 = YY[SEL8]; XS8 = XX[SEL8]
XN8 = DX[SEL8] / 10.0; YN8 = DY[SEL8] / 10.0
RS8 = R2[SEL8]

YS5 = YY[SEL5]; XS5 = XX[SEL5]
XN5 = DX[SEL5] / 10.0; YN5 = DY[SEL5] / 10.0
RS5 = R2[SEL5]
W5 = np.exp(-RS5 / (2.0 * 3.5 ** 2))

WC = np.exp(-R2 / (2.0 * 6.0 ** 2)) * SEL
FWC = np.fft.rfft2(WC)
MWC = float(WC.sum())


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if (not np.isfinite(d)) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _pre(X):
    return X - nd.grey_opening(nd.gaussian_filter(X, 0.7), size=5)


def _clip_pair(a, b):
    s = 0.5 * float(np.percentile(a[SEL], 99.0)) + 1e-6
    if not np.isfinite(s) or s <= 1e-6:
        s = 1e-6
    return s * np.arcsinh(a / s), s * np.arcsinh(b / s)


def _count_peaks(a):
    S = nd.gaussian_filter(a, 0.7)
    cen = S[SEL]
    med = float(np.median(cen))
    mad = 1.4826 * float(np.median(np.abs(cen - med))) + 1e-9
    p99 = float(np.percentile(cen, 99.0))
    hi = p99 - med
    if hi <= 1e-9:
        return 0
    thr = med + max(2.4 * mad, 0.10 * hi)
    mx = nd.maximum_filter(S, size=3)
    pk = (S == mx) & (S > thr) & SEL
    return int(np.count_nonzero(pk))


def _candidates(a, b):
    A1 = float((WC * a).sum())
    A2 = float((WC * a * a).sum())
    varA = A2 - A1 * A1 / MWC
    if (not np.isfinite(varA)) or varA <= 1e-12:
        return [(0.0, 0.0)]

    Fwa = np.fft.rfft2(WC * a)
    Fb = np.fft.rfft2(b)
    Fb2 = np.fft.rfft2(b * b)

    cAB = np.fft.fftshift(np.fft.irfft2(np.conj(Fwa) * Fb, s=(N, N)))
    cB = np.fft.fftshift(np.fft.irfft2(np.conj(FWC) * Fb, s=(N, N)))
    cB2 = np.fft.fftshift(np.fft.irfft2(np.conj(FWC) * Fb2, s=(N, N)))

    num = cAB - (A1 / MWC) * cB
    vb = cB2 - cB * cB / MWC
    ok = vb > max(1e-12, 0.012 * varA)
    ncc = np.full((N, N), -2.0, float)
    if np.any(ok):
        q = num[ok] / np.sqrt(varA * vb[ok])
        ncc[ok] = np.clip(q, -1.5, 1.5)

    R = RSEARCH
    cen = N // 2
    S = ncc[cen - R:cen + R + 1, cen - R:cen + R + 1]
    smax = float(S.max())
    if (not np.isfinite(smax)) or smax <= 0.02:
        return [(0.0, 0.0)]

    mx = nd.maximum_filter(S, size=3)
    pk = (S == mx) & (S > 0.20 * smax)
    pk[[0, -1], :] = False
    pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk)
    out = []
    if len(ii):
        order = np.argsort(-S[ii, jj])
        for k in order:
            i = int(ii[k]); j = int(jj[k])
            u = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
            v = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
            if all((u - p[0]) ** 2 + (v - p[1]) ** 2 > 1.2 ** 2 for p in out):
                out.append((float(u), float(v)))
            if len(out) >= 4:
                break
    if not out:
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        out.append((float(j - R), float(i - R)))
    if len(out) < 4 and all(np.hypot(u, v) > 1.5 for u, v in out):
        out.append((0.0, 0.0))
    return out


def _make_one_stage(a_s, b_s, mask, its, win):
    gy, gx = np.gradient(a_s)
    av = a_s[mask]
    axs = gx[mask]
    ays = gy[mask]
    cb = nd.spline_filter(b_s, 3, mode='nearest')
    gyb, gxb = np.gradient(b_s)
    gxb = nd.spline_filter(gxb, 3, mode='nearest')
    gyb = nd.spline_filter(gyb, 3, mode='nearest')
    w0 = np.exp(-R2[mask] / (2.0 * win * win))
    sw0 = float(w0.sum()) + 1e-12
    return (its, av, axs, ays, cb, gxb, gyb, w0, sw0)


def _make_stages(a, b, sig_final):
    out = []
    for blur, its, win in ((1.5, 6, 6.0), (0.8, 4, 5.5), (0.0, 5, sig_final)):
        if blur > 0.0:
            a_s = nd.gaussian_filter(a, blur, mode='nearest')
            b_s = nd.gaussian_filter(b, blur, mode='nearest')
        else:
            a_s = a
            b_s = b
        out.append(_make_one_stage(a_s, b_s, SEL, its, win))
    return out


def _lk(p, stages, ys, xs, xn, yn):
    p = np.array(p, float)
    n = ys.size
    J = np.empty((n, 6), float)
    for its, av, axs, ays, cb, gxb, gyb, w0, sw0 in stages:
        for _ in range(its):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            yb = ys + V
            xb = xs + U
            bw = nd.map_coordinates(cb, [yb, xb], order=3, mode='nearest', prefilter=False)
            bx = nd.map_coordinates(gxb, [yb, xb], order=3, mode='nearest', prefilter=False)
            by = nd.map_coordinates(gyb, [yb, xb], order=3, mode='nearest', prefilter=False)

            inside = (yb >= 0.0) & (yb <= N - 1.0) & (xb >= 0.0) & (xb <= N - 1.0)
            r = bw - av
            sc = np.sqrt(float((w0 * r * r).sum()) / sw0) + 1e-9
            w = w0 * inside / (1.0 + (r / (2.0 * sc)) ** 2)

            gx = 0.5 * (axs + bx)
            gy = 0.5 * (ays + by)
            J[:, 0] = gx
            J[:, 1] = gx * xn
            J[:, 2] = gx * yn
            J[:, 3] = gy
            J[:, 4] = gy * xn
            J[:, 5] = gy * yn

            H = J.T @ (J * w[:, None])
            H += np.eye(6) * (1e-4 * float(np.trace(H)) + 1e-12)
            rhs = J.T @ (w * r)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[3] = np.clip(dp[3], -1.2, 1.2)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.55, 0.55)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1.2e-3:
                break
    return p


def _warp_b(p, cb, ys, xs, xn, yn):
    U = p[0] + p[1] * xn + p[2] * yn
    V = p[3] + p[4] * xn + p[5] * yn
    return nd.map_coordinates(cb, [ys + V, xs + U], order=3,
                              mode='nearest', prefilter=False)


def _cost(p, cb, av, ys, xs, xn, yn, W):
    bw = _warp_b(p, cb, ys, xs, xn, yn)
    r = bw - av
    sw = float(W.sum()) + 1e-12
    sc = np.sqrt(float((W * av * av).sum()) / sw) + 1e-9
    return float((W * np.log1p((r / (2.0 * sc)) ** 2)).sum() / sw)


def _quality(p, cb, av, ys, xs, xn, yn, W):
    bw = _warp_b(p, cb, ys, xs, xn, yn)
    sw = float(W.sum()) + 1e-12
    ma = float((W * av).sum() / sw)
    mb = float((W * bw).sum() / sw)
    da = av - ma
    db = bw - mb
    va = float((W * da * da).sum())
    vb = float((W * db * db).sum())
    if va <= 1e-12 or vb <= 1e-12:
        return 0.0
    q = float((W * da * db).sum()) / np.sqrt(va * vb + 1e-20)
    if not np.isfinite(q):
        return 0.0
    return float(np.clip(q, -1.0, 1.0))


def _variant(a, b, npart):
    if npart >= 25:
        sig = 4.4
    elif npart >= 12:
        sig = 5.0
    elif npart >= 5:
        sig = 5.5
    else:
        sig = 6.0

    stages = _make_stages(a, b, sig)
    cands = _candidates(a, b)
    fin = stages[-1]
    cb = fin[4]
    av = fin[1]
    wfin = fin[7]

    vals = []
    for u0, v0 in cands:
        p0 = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
        p = _lk(p0, stages, YS, XS, XN, YN)
        if not np.all(np.isfinite(p)):
            continue
        if np.hypot(p[0], p[3]) > 30.0:
            continue
        c = _cost(p, cb, av, YS, XS, XN, YN, wfin) + \
            _cost(p, cb, av, YS, XS, XN, YN, W1S)
        if np.isfinite(c):
            vals.append((c, p))

    if not vals:
        return None

    vals.sort(key=lambda z: z[0])
    clusters = []
    for c, p in vals:
        found = False
        for cl in clusters:
            if np.hypot(p[0] - cl[1][0], p[3] - cl[1][3]) < 0.22:
                if c < cl[0]:
                    cl[0] = c
                    cl[1] = p
                found = True
                break
        if not found:
            clusters.append([c, p])

    cmin = min(cl[0] for cl in clusters)
    tau = max(0.015, 0.06 * max(cmin, 1e-6))
    sw = 0.0
    pavg = np.zeros(6, float)
    for c, p in clusters:
        wt = np.exp(-(c - cmin) / tau)
        if wt < 0.05:
            continue
        sw += wt
        pavg += wt * p
    if sw <= 1e-12:
        p = min(clusters, key=lambda z: z[0])[1].copy()
    else:
        p = pavg / sw

    if not np.all(np.isfinite(p)):
        p = min(clusters, key=lambda z: z[0])[1].copy()

    if npart >= 20:
        gy, gx = np.gradient(a)
        av8 = a[SEL8]
        ax8 = gx[SEL8]
        ay8 = gy[SEL8]
        w8 = np.exp(-RS8 / (2.0 * 3.5 ** 2))
        sw8 = float(w8.sum()) + 1e-12
        stc = (5, av8, ax8, ay8, cb, fin[5], fin[6], w8, sw8)
        pcom = _lk(p.copy(), (stc,), YS8, XS8, XN8, YN8)
        if np.all(np.isfinite(pcom)):
            av5 = a[SEL5]
            c_b = _cost(p, cb, av5, YS5, XS5, XN5, YN5, W5)
            c_c = _cost(pcom, cb, av5, YS5, XS5, XN5, YN5, W5)
            if c_c < 0.985 * c_b:
                p = pcom

    av5 = a[SEL5]
    q = _quality(p, cb, av5, YS5, XS5, XN5, YN5, W5)
    return float(p[0]), float(p[3]), q


def estimate(A, B, G):
    A64 = np.asarray(A, float)[32:96, 32:96]
    B64 = np.asarray(B, float)[32:96, 32:96]

    a = _pre(A64)
    b = _pre(B64)

    if float(np.max(np.abs(a[SEL]), initial=0.0)) <= 1e-12:
        return 0.0, 0.0

    npart = _count_peaks(a)

    r1 = _variant(a, b, npart)
    ac, bc = _clip_pair(a, b)
    r2 = _variant(ac, bc, npart)

    if r1 is None and r2 is None:
        return 0.0, 0.0
    if r1 is None:
        u, v = r2[0], r2[1]
    elif r2 is None:
        u, v = r1[0], r1[1]
    else:
        u1, v1, q1 = r1
        u2, v2, q2 = r2
        d = np.hypot(u1 - u2, v1 - v2)
        if d < 0.30:
            u = 0.5 * (u1 + u2)
            v = 0.5 * (v1 + v2)
        elif q1 > q2 + 0.04:
            u, v = u1, v1
        elif q2 > q1 + 0.04:
            u, v = u2, v2
        else:
            u = 0.5 * (u1 + u2)
            v = 0.5 * (v1 + v2)

    if not np.isfinite(u):
        u = 0.0
    if not np.isfinite(v):
        v = 0.0
    return float(np.clip(u, -35.0, 35.0)), float(np.clip(v, -35.0, 35.0))
