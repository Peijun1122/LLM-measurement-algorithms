import numpy as np
from scipy import ndimage as nd

FULL = 128
C0 = 63.5
YF, XF = np.mgrid[:FULL, :FULL].astype(float)
DXF, DYF = XF - C0, YF - C0
QF = np.maximum(np.abs(DXF), np.abs(DYF))
MASK_A = QF <= 12.2
MASK_B = QF <= 22.0
WA = np.exp(-(DXF * DXF + DYF * DYF) / (2.0 * 8.0 ** 2)) * MASK_A
WB = np.clip((22.0 - QF) / 2.0, 0.0, 1.0)

CN = 64
CC = 31.5
Y64, X64 = np.mgrid[:CN, :CN].astype(float)
_dx64 = X64 - CC
_dy64 = Y64 - CC
SEL = (np.abs(_dx64) <= 11.8) & (np.abs(_dy64) <= 11.8)
YS = Y64[SEL]
XS = X64[SEL]
XN = _dx64[SEL] / 12.0
YN = _dy64[SEL] / 12.0
W0 = np.exp(-(_dx64[SEL] ** 2 + _dy64[SEL] ** 2) / (2.0 * 6.5 ** 2))
SW0 = float(W0.sum()) + 1e-12


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, B, G):
    da = np.asarray(A, float) - np.asarray(G, float)
    db = np.asarray(B, float) - np.asarray(G, float)
    hpa = da - nd.gaussian_filter(da, 4.0)
    hpb = db - nd.gaussian_filter(db, 4.0)
    both = np.concatenate([hpa.ravel()[::4], hpb.ravel()[::4]])
    med = float(np.median(both))
    mad = 1.4826 * float(np.median(np.abs(both - med))) + 1e-9
    sc = max(3.5 * mad, 1e-6)
    za = np.arcsinh(np.clip(hpa - med, 0.0, None) / sc)
    zb = np.arcsinh(np.clip(hpb - med, 0.0, None) / sc)
    return hpa, hpb, za, zb


def _detect(D, mask, cap):
    S = nd.gaussian_filter(D, 0.75)
    med = float(np.median(S))
    mad = 1.4826 * float(np.median(np.abs(S - med))) + 1e-9
    thr = med + 1.6 * mad
    mx = nd.maximum_filter(S, size=3)
    pk = (S == mx) & (S > thr) & mask
    pk[0, :] = False
    pk[-1, :] = False
    pk[:, 0] = False
    pk[:, -1] = False
    ii, jj = np.nonzero(pk)
    if len(ii) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    vals = S[ii, jj]
    if len(ii) > cap:
        o = np.argsort(-vals)[:cap]
        ii, jj, vals = ii[o], jj[o], vals[o]
    ys = np.empty(len(ii))
    xs = np.empty(len(ii))
    for k in range(len(ii)):
        i = int(ii[k]); j = int(jj[k])
        l = S[i, j - 1] - med
        m = S[i, j] - med
        r = S[i, j + 1] - med
        u = S[i - 1, j] - med
        d = S[i + 1, j] - med
        if m <= 1e-9:
            dx = dy = 0.0
        else:
            if l > 0.03 * m and r > 0.03 * m:
                l1, m1, r1 = np.log(l), np.log(m), np.log(r)
            else:
                l1, m1, r1 = l, m, r
            if u > 0.03 * m and d > 0.03 * m:
                u1, m2, d1 = np.log(u), np.log(m), np.log(d)
            else:
                u1, m2, d1 = u, m, d
            dx = _p3(l1, m1, r1)
            dy = _p3(u1, m2, d1)
        xs[k] = j + dx
        ys[k] = i + dy
    return ys, xs, np.maximum(vals - med, 1e-9)


def _candidates(za, zb):
    c = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(za * WA)) * np.fft.rfft2(zb * WB),
                      s=(FULL, FULL))
    ).real
    R = 18
    cen = FULL // 2
    S = c[cen - R:cen + R + 1, cen - R:cen + R + 1]
    smax = float(S.max())
    out = []
    if smax > 0.0:
        mx = nd.maximum_filter(S, size=3)
        pk = (S == mx) & (S > 0.20 * smax)
        pk[[0, -1], :] = False
        pk[:, [0, -1]] = False
        ii, jj = np.nonzero(pk)
        if len(ii):
            o = np.argsort(-S[ii, jj])
            for k in o[:8]:
                i = int(ii[k]); j = int(jj[k])
                u = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
                v = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
                if all((u - a) ** 2 + (v - b) ** 2 > 1.44 for a, b in out):
                    out.append((float(u), float(v)))
                if len(out) >= 4:
                    break
    if not out:
        i, j = np.unravel_index(np.argmax(S), S.shape)
        out.append((float(j - R), float(i - R)))
    if all(u * u + v * v > 1.5 for u, v in out):
        out.append((0.0, 0.0))
    return out[:5]


def _lk_fallback(za, zb, starts):
    A = za[32:96, 32:96]
    B = zb[32:96, 32:96]
    scales = []
    for sg, its in ((1.4, 7), (0.65, 5), (0.0, 4)):
        if sg > 0.0:
            a = nd.gaussian_filter(A, sg)
            b = nd.gaussian_filter(B, sg)
        else:
            a = A
            b = B
        cb = nd.spline_filter(b, 3, mode='nearest')
        gy, gx = np.gradient(a)
        scales.append((a[SEL], gx[SEL], gy[SEL], cb, its))

    def fit(st):
        p = np.array([st[0], 0.0, 0.0, st[1], 0.0, 0.0], float)
        for a_s, gxa, gya, cb, its in scales:
            J = np.stack([gxa, gxa * XN, gxa * YN,
                          gya, gya * XN, gya * YN], axis=1)
            for _ in range(its):
                U = p[0] + p[1] * XN + p[2] * YN
                V = p[3] + p[4] * XN + p[5] * YN
                yb = YS + V
                xb = XS + U
                ins = (yb >= 0.0) & (yb <= CN - 1.0) & (xb >= 0.0) & (xb <= CN - 1.0)
                bw = nd.map_coordinates(cb, [yb, xb], order=3, mode='nearest',
                                        prefilter=False)
                r = bw - a_s
                if np.any(ins):
                    ri = r[ins]
                    mad = 1.4826 * float(np.median(np.abs(ri - np.median(ri)))) + 1e-8
                    rms = float(np.sqrt(np.mean(ri * ri))) + 1e-8
                else:
                    mad = rms = 1.0
                sc = max(mad, 0.20 * rms, 0.03)
                w = W0 * ins / (1.0 + (r / (2.4 * sc)) ** 2)
                H = J.T @ (J * w[:, None])
                tr = float(np.trace(H))
                H += np.eye(6) * (1.0e-3 * tr + 1.0e-9)
                dp = -np.linalg.solve(H, J.T @ (w * r))
                dp[0] = np.clip(dp[0], -1.0, 1.0)
                dp[3] = np.clip(dp[3], -1.0, 1.0)
                dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
                p = p + dp
                if abs(dp[0]) + abs(dp[3]) + 0.3 * np.abs(dp[[1, 2, 4, 5]]).sum() < 1e-3:
                    break
        return p

    def score(p):
        a_s, _, _, cb, _ = scales[-1]
        U = p[0] + p[1] * XN + p[2] * YN
        V = p[3] + p[4] * XN + p[5] * YN
        bw = nd.map_coordinates(cb, [YS + V, XS + U], order=3, mode='nearest',
                                prefilter=False)
        r = bw - a_s
        sA = float(np.sqrt((W0 * a_s * a_s).sum() / SW0)) + 1e-6
        return float((W0 * np.log1p((r / (2.0 * sA)) ** 2)).sum() / SW0)

    best = None
    for st in starts:
        p = fit(st)
        e = score(p)
        if best is None or e < best[0] - 1e-9:
            best = (e, p)
    return float(best[1][0]), float(best[1][3])


def _match_pred(ap, bp, pred, gate):
    d2 = ((pred[:, None, :] - bp[None, :, :]) ** 2).sum(-1)
    jb = np.argmin(d2, axis=1)
    dm = np.sqrt(d2[np.arange(len(pred)), jb])
    order = np.argsort(dm)
    used = np.zeros(len(bp), dtype=bool)
    mi = []
    mj = []
    md = []
    for i in order:
        if dm[i] >= gate:
            break
        j = int(jb[i])
        if not used[j]:
            used[j] = True
            mi.append(int(i))
            mj.append(j)
            md.append(float(dm[i]))
    return np.array(mi, int), np.array(mj, int), np.array(md, float)


def estimate(A, B, G):
    hpa, hpb, za, zb = _prep(A, B, G)
    cands = _candidates(za, zb)

    ays, axs, aq = _detect(hpa, MASK_A, 240)
    bys, bxs, bq = _detect(hpb, MASK_B, 420)

    if len(ays) >= 3 and len(bys) >= 3:
        ap = np.column_stack([axs, ays])
        bp = np.column_stack([bxs, bys])
        na = len(ap)
        bestd2 = np.full(na, 1e9)
        d = np.zeros((na, 2))
        for u0, v0 in cands:
            pred = ap + np.array([u0, v0])
            d2 = ((pred[:, None, :] - bp[None, :, :]) ** 2).sum(-1)
            dm = d2.min(axis=1)
            upd = dm < bestd2
            bestd2[upd] = dm[upd]
            d[upd, 0] = u0
            d[upd, 1] = v0

        rho = float(np.clip(na / 576.0, 0.005, 0.16))
        sig = float(np.clip(0.55 / np.sqrt(rho), 4.0, 7.5))
        sigf = float(np.clip(0.85 * sig, 4.0, 6.5))
        sd = 1.7

        for gate in (2.7, 1.95, 1.35):
            pred = ap + d
            mi, mj, dm = _match_pred(ap, bp, pred, gate)
            if len(mi) < 2:
                continue
            M = bp[mj] - ap[mi]
            Dmat = ((ap[:, None, :] - ap[mi][None, :, :]) ** 2).sum(-1)
            Ksp = np.exp(-Dmat / (2.0 * sig * sig))
            diff = M[None, :, :] - d[:, None, :]
            Kd = np.exp(-(diff ** 2).sum(-1) / (2.0 * sd * sd))
            W = Ksp * (Kd + 0.015)
            sw = W.sum(axis=1) + 1e-12
            d = (W @ M) / sw[:, None]

        mi, mj, dm = _match_pred(ap, bp, ap + d, 1.45)
        if len(mi) >= 4:
            M = bp[mj] - ap[mi]
            rx = ap[mi, 0] - C0
            ry = ap[mi, 1] - C0
            w = np.exp(-(rx * rx + ry * ry) / (2.0 * sigf * sigf))
            w *= np.exp(-0.5 * (dm / 0.9) ** 2)
            res = np.linalg.norm(M - d[mi], axis=1)
            w *= np.exp(-0.5 * (res / 1.0) ** 2)
            sw = float(w.sum())
            neff = sw * sw / (float((w * w).sum()) + 1e-12)
            wA = float(np.exp(-(ap[:, 0] - C0) ** 2 / (2 * sigf * sigf)
                              - (ap[:, 1] - C0) ** 2 / (2 * sigf * sigf)).sum()) + 1e-12
            if neff >= 2.0 and sw / wA >= 0.30:
                u = float((w * M[:, 0]).sum() / (sw + 1e-12))
                v = float((w * M[:, 1]).sum() / (sw + 1e-12))
                return u, v

    return _lk_fallback(za, zb, cands)
