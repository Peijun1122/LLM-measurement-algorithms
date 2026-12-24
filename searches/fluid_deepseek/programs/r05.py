import numpy as np
from scipy import ndimage as nd

# Work on a 64x64 crop around the centre.
N = 64
C = 31.5
Y, X = np.mgrid[:N, :N].astype(float)
RX = X - C
RY = Y - C
CM_CAND = (np.abs(RX) <= 12.2) & (np.abs(RY) <= 12.2)
# Soft window used for material support: full inside central 24, tapered to 14 px.
_q = np.maximum(np.abs(RX), np.abs(RY))
CM_SUP = np.clip((14.0 - _q) / 2.0, 0.0, 1.0)
OFFS = (-3.3, 0.0, 3.3)


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, B, G):
    def raw(I):
        d = nd.gaussian_filter(np.asarray(I, float) - np.asarray(G, float), 0.55)
        t = d - nd.grey_opening(d, size=5)
        return np.clip(t, 0.0, None)

    ta = raw(A)[32:96, 32:96]
    tb = raw(B)[32:96, 32:96]
    both = np.concatenate([ta[8:56, 8:56].ravel(), tb[8:56, 8:56].ravel()])
    p99 = float(np.percentile(both, 99.0))
    s = 0.5 * p99 + 1e-6
    za = np.arcsinh(ta / s)
    zb = np.arcsinh(tb / s)
    return za, zb


def _density(za):
    S = nd.gaussian_filter(za, 0.65)
    region = (np.abs(RY) <= 22.0) & (np.abs(RX) <= 22.0)
    mx = nd.maximum_filter(S, size=3)
    pk = (S == mx) & (S > 0.35) & region
    n = float(pk.sum())
    area = max(float(region.sum()), 1.0)
    return float(np.clip(n / area, 0.005, 0.13))


def _candidates(za, zb):
    w = np.exp(-(RX * RX + RY * RY) / (2.0 * 7.0 ** 2)) * CM_CAND
    c = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(za * w)) * np.fft.rfft2(zb), s=(N, N))
    ).real
    R = 18
    cen = N // 2
    S = c[cen - R:cen + R + 1, cen - R:cen + R + 1]
    smax = float(S.max())
    out = []
    if smax > 0.0:
        mx = nd.maximum_filter(S, size=3)
        pk = (S == mx) & (S > 0.18 * smax)
        pk[[0, -1], :] = False
        pk[:, [0, -1]] = False
        ii, jj = np.nonzero(pk)
        if len(ii):
            order = np.argsort(-S[ii, jj])[:4]
            for k in order:
                i = int(ii[k])
                j = int(jj[k])
                u = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
                v = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
                out.append((float(u), float(v)))
        else:
            i, j = np.unravel_index(np.argmax(S), S.shape)
            out.append((float(j - R), float(i - R)))
    if not out:
        out.append((0.0, 0.0))
    if all(np.hypot(u, v) > 1.0 for u, v in out):
        out.append((0.0, 0.0))
    return out[:5]


def _make_scales(za, zb):
    data = []
    for sg in (1.30, 0.60, 0.0):
        if sg > 0.0:
            a = nd.gaussian_filter(za, sg)
            b = nd.gaussian_filter(zb, sg)
        else:
            a = za
            b = zb
        gy, gx = np.gradient(a)
        cb = nd.spline_filter(b, 3, mode='nearest')
        data.append((a, gx, gy, cb))
    return data


def _fit_node(yc, xc, sig, cands, scales):
    # local weighted support
    rr2 = (Y - yc) ** 2 + (X - xc) ** 2
    rad = 2.6 * sig
    sel = (rr2 <= rad * rad) & (CM_SUP > 0.0)
    if int(sel.sum()) < 30:
        sel = (rr2 <= (rad * 1.35) ** 2) & (CM_SUP > 0.0)
    ys = Y[sel]
    xs = X[sel]
    rsel = rr2[sel]
    wn = max(sig, 3.0)
    xn = (xs - xc) / wn
    yn = (ys - yc) / wn
    w0 = np.exp(-rsel / (2.0 * sig * sig)) * CM_SUP[sel]
    sw0 = float(w0.sum()) + 1e-12

    def run(p, si, its):
        a, gx, gy, cb = scales[si]
        av = a[sel]
        gxs = gx[sel]
        gys = gy[sel]
        Jbase = np.stack([gxs, gxs * xn, gxs * yn,
                          gys, gys * xn, gys * yn], axis=1)
        for _ in range(its):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            yb = ys + V
            xb = xs + U
            inside = (yb >= 0.0) & (yb <= N - 1.0) & (xb >= 0.0) & (xb <= N - 1.0)
            bw = nd.map_coordinates(cb, [yb, xb], order=3, mode='nearest', prefilter=False)
            r = bw - av
            if np.any(inside):
                ri = r[inside]
                med = float(np.median(ri))
                mad = 1.4826 * float(np.median(np.abs(ri - med))) + 1e-8
                rms = float(np.sqrt(np.mean(ri * ri))) + 1e-8
            else:
                mad = 1.0
                rms = 1.0
            sc = max(mad, 0.25 * rms, 1e-4)
            w = w0 * inside / (1.0 + (r / (2.6 * sc)) ** 2)
            J = Jbase
            H = J.T @ (J * w[:, None])
            tr = float(np.trace(H))
            H += np.eye(6) * (1.0e-3 * tr + 1.0e-10)
            rhs = J.T @ (w * r)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            dp[0] = np.clip(dp[0], -0.9, 0.9)
            dp[3] = np.clip(dp[3], -0.9, 0.9)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.35, 0.35)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 5.0e-4:
                break
        return p

    def cost(p, si):
        a, gx, gy, cb = scales[si]
        av = a[sel]
        U = p[0] + p[1] * xn + p[2] * yn
        V = p[3] + p[4] * xn + p[5] * yn
        bw = nd.map_coordinates(cb, [ys + V, xs + U], order=3,
                                mode='nearest', prefilter=False)
        r = bw - av
        sA = float(np.sqrt((w0 * av * av).sum() / sw0)) + 1e-4
        return float((w0 * np.log1p((r / (2.0 * sA)) ** 2)).sum() / sw0)

    best = None
    for u0, v0 in cands:
        p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
        p = run(p, 0, 5)
        e = cost(p, 0)
        if best is None or e < best[0] - 1e-9:
            best = (e, p)

    p = best[1]
    p = run(p, 1, 5)
    p = run(p, 2, 5)

    # final local normalised correlation for reliability weighting
    a, gx, gy, cb = scales[2]
    av = a[sel]
    U = p[0] + p[1] * xn + p[2] * yn
    V = p[3] + p[4] * xn + p[5] * yn
    yb = ys + V
    xb = xs + U
    inside = (yb >= 0.0) & (yb <= N - 1.0) & (xb >= 0.0) & (xb <= N - 1.0)
    bw = nd.map_coordinates(cb, [yb, xb], order=3, mode='nearest', prefilter=False)
    w = w0 * inside
    num = float((w * av * bw).sum())
    den = np.sqrt(float((w * av * av).sum()) * float((w * bw * bw).sum())) + 1e-9
    corr = num / den
    return float(p[0]), float(p[3]), corr


def estimate(A, B, G):
    za, zb = _prep(A, B, G)
    rho = _density(za)
    # dense flow -> compact local support; sparse flow -> wider support
    sig = float(np.clip(np.sqrt(3.5 / (2.0 * np.pi * rho)), 4.0, 6.5))

    cands = _candidates(za, zb)
    scales = _make_scales(za, zb)

    us = []
    vs = []
    qs = []
    for dy in OFFS:
        for dx in OFFS:
            u, v, q = _fit_node(C + dy, C + dx, sig, cands, scales)
            us.append(u)
            vs.append(v)
            qs.append(q)

    us = np.asarray(us)
    vs = np.asarray(vs)
    qs = np.asarray(qs)

    # equal spatial quadrature weights; only clearly failed nodes are suppressed
    med = float(np.median(qs))
    if med > 0.02:
        wt = np.where(qs >= 0.50 * med, 1.0, 0.12)
    else:
        wt = np.ones_like(qs)
    sw = float(wt.sum()) + 1e-12
    u = float((wt * us).sum() / sw)
    v = float((wt * vs).sum() / sw)
    return u, v
