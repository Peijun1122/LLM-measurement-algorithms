import numpy as np
from scipy import ndimage as nd

N = 64
C = 31.5
RSEARCH = 18

YY, XX = np.mgrid[:N, :N].astype(float)
DX = XX - C
DY = YY - C
R2 = DX * DX + DY * DY

_SELC = (DX * DX + DY * DY) <= 11.8 ** 2
_WCORR = np.exp(-R2 / (2.0 * 6.5 ** 2)) * _SELC
_WCORR_SUM = float(_WCORR.sum()) + 1e-12
_CENMASK = (np.abs(DX) <= 12.0) & (np.abs(DY) <= 12.0)


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if (not np.isfinite(d)) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _candidates(a, b):
    ma = float((_WCORR * a).sum() / _WCORR_SUM)
    aa = (a - ma) * _WCORR
    c = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(b)).real
    )
    o = N // 2
    S = c[o - RSEARCH:o + RSEARCH + 1, o - RSEARCH:o + RSEARCH + 1]
    mx = float(S.max())
    if (not np.isfinite(mx)) or mx <= 0.0:
        return [(0.0, 0.0)]

    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.18 * mx)
    pk[[0, -1], :] = False
    pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk)
    out = []
    if len(ii):
        order = np.argsort(-S[ii, jj])
        for k in order:
            i = int(ii[k])
            j = int(jj[k])
            u = float(j - RSEARCH + _p3(S[i, j - 1], S[i, j], S[i, j + 1]))
            v = float(i - RSEARCH + _p3(S[i - 1, j], S[i, j], S[i + 1, j]))
            if all((u - p[0]) ** 2 + (v - p[1]) ** 2 > 2.0 ** 2 for p in out):
                out.append((u, v))
            if len(out) >= 3:
                break

    if not out:
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        u = float(j - RSEARCH)
        v = float(i - RSEARCH)
        out.append((u, v))

    if len(out) < 4 and all(np.hypot(p[0], p[1]) > 1.2 for p in out):
        out.append((0.0, 0.0))
    return out


def _count_particles(img):
    S = nd.gaussian_filter(img, 0.6)
    cen = S[_CENMASK]
    med = float(np.median(cen))
    mad = 1.4826 * float(np.median(np.abs(cen - med))) + 1e-9
    p995 = float(np.percentile(cen, 99.5))
    delta = max(4.0 * mad, 0.12 * max(p995 - med, 0.0))
    if delta <= 1e-9:
        return 0
    thr = med + delta
    mn = nd.maximum_filter(S, size=3)
    pk = (S == mn) & (S > thr) & _CENMASK
    return int(pk.sum())


def _make_stages(a, b, sel, wbase):
    stages = []
    for sg, its in ((1.2, 5), (0.55, 4), (0.0, 4)):
        if sg > 0.0:
            asm = nd.gaussian_filter(a, sg)
            bsm = nd.gaussian_filter(b, sg)
        else:
            asm = a
            bsm = b
        gy, gx = np.gradient(asm)
        ax = gx[sel]
        ay = gy[sel]
        av = asm[sel]
        cb = nd.spline_filter(bsm, 3, mode='nearest')
        gyb, gxb = np.gradient(bsm)
        stages.append((av, ax, ay, cb, gxb, gyb, its))
    return stages


def _lk(start, stages, ys, xs, xn, yn, wbase):
    p = np.array([start[0], 0.0, 0.0, start[1], 0.0, 0.0], float)
    sw0 = float(wbase.sum()) + 1e-12

    for av, ax, ay, cb, gxb, gyb, its in stages:
        for _ in range(its):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            yb = ys + V
            xb = xs + U

            bw = nd.map_coordinates(cb, [yb, xb], order=3, mode='nearest', prefilter=False)
            bx = nd.map_coordinates(gxb, [yb, xb], order=1, mode='nearest')
            by = nd.map_coordinates(gyb, [yb, xb], order=1, mode='nearest')

            inside = (yb >= 0.0) & (yb <= N - 1.0) & (xb >= 0.0) & (xb <= N - 1.0)
            r = bw - av
            rms = float(np.sqrt(np.sum(wbase * r * r) / sw0)) + 1e-9
            medr = float(np.median(r))
            madr = 1.4826 * float(np.median(np.abs(r - medr)))
            sc = max(madr, 0.18 * rms, 1e-6)
            w = wbase * inside / (1.0 + (r / (2.0 * sc)) ** 2)

            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            J = np.stack([gx, gx * xn, gx * yn,
                          gy, gy * xn, gy * yn], axis=1)
            H = J.T @ (J * w[:, None])
            H += np.eye(6) * (1e-4 * float(np.trace(H)) + 1e-12)
            rhs = J.T @ (w * r)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break

            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.6, 0.6)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1.5e-3:
                break
    return p


def _ncc(p, av, cb, ys, xs, xn, yn, wbase):
    U = p[0] + p[1] * xn + p[2] * yn
    V = p[3] + p[4] * xn + p[5] * yn
    yb = ys + V
    xb = xs + U
    bw = nd.map_coordinates(cb, [yb, xb], order=3, mode='nearest', prefilter=False)
    inside = (yb >= 0.0) & (yb <= N - 1.0) & (xb >= 0.0) & (xb <= N - 1.0)
    w = wbase * inside
    sw = float(w.sum())
    if sw <= 1e-9:
        return 0.0
    ma = float((w * av).sum() / sw)
    mb = float((w * bw).sum() / sw)
    da = av - ma
    db = bw - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va <= 1e-12 or vb <= 1e-12:
        return 0.0
    cov = float((w * da * db).sum())
    q = cov / np.sqrt(va * vb + 1e-20)
    if not np.isfinite(q):
        return 0.0
    return float(np.clip(q, 0.0, 1.0))


def estimate(A, B, G):
    A = np.asarray(A, float)[32:96, 32:96]
    B = np.asarray(B, float)[32:96, 32:96]
    G = np.asarray(G, float)[32:96, 32:96]

    da = np.clip(A - G, 0.0, None)
    db = np.clip(B - G, 0.0, None)
    da = nd.gaussian_filter(da, 0.55, mode='nearest')
    db = nd.gaussian_filter(db, 0.55, mode='nearest')

    if float(da[_SELC].max(initial=0.0)) <= 1e-12 or float(db.max(initial=0.0)) <= 1e-12:
        return 0.0, 0.0

    cnt = _count_particles(da)
    if cnt >= 20:
        sig, rad = 4.8, 9.2
    elif cnt >= 7:
        sig, rad = 5.4, 10.6
    else:
        sig, rad = 6.0, 11.8

    sel = R2 <= rad * rad
    ys = YY[sel]
    xs = XX[sel]
    xn = DX[sel] / 10.0
    yn = DY[sel] / 10.0
    wbase = np.exp(-R2[sel] / (2.0 * sig * sig))

    p99 = float(np.percentile(da[_SELC], 99.0))
    scale = 0.5 * p99 + 1e-6
    ca = scale * np.arcsinh(da / scale)
    cb_img = scale * np.arcsinh(db / scale)

    reps = ((da, db), (ca, cb_img))
    results = []
    stage_store = []

    for ra, rb in reps:
        cands = _candidates(ra, rb)
        stages = _make_stages(ra, rb, sel, wbase)
        stage_store.append(stages)
        for st in cands:
            p = _lk(st, stages, ys, xs, xn, yn, wbase)
            if not np.all(np.isfinite(p)):
                continue
            if abs(p[0]) > 24.0 or abs(p[3]) > 24.0:
                continue
            results.append(p)

    if not results:
        return 0.0, 0.0

    raw_stage = stage_store[0][-1]
    comp_stage = stage_store[1][-1]
    raw_av, raw_cb = raw_stage[0], raw_stage[3]
    comp_av, comp_cb = comp_stage[0], comp_stage[3]

    clusters = []
    for p in results:
        qr = _ncc(p, raw_av, raw_cb, ys, xs, xn, yn, wbase)
        qc = _ncc(p, comp_av, comp_cb, ys, xs, xn, yn, wbase)
        q = 0.5 * (qr + qc)
        u = float(p[0])
        v = float(p[3])
        found = False
        for cl in clusters:
            if np.hypot(u - cl[0], v - cl[1]) < 0.45:
                if q > cl[2]:
                    cl[0] = u
                    cl[1] = v
                    cl[2] = q
                    cl[3] = p
                found = True
                break
        if not found:
            clusters.append([u, v, q, p])

    qbest = max(cl[2] for cl in clusters)
    if qbest <= 1e-4:
        cl = max(clusters, key=lambda z: z[2])
        return float(cl[0]), float(cl[1])

    sw = 0.0
    su = 0.0
    sv = 0.0
    for cl in clusters:
        q = cl[2]
        if q <= 0.0:
            continue
        rel = q / qbest
        wt = rel ** 8
        sw += wt
        su += wt * cl[0]
        sv += wt * cl[1]

    if sw <= 1e-12:
        cl = max(clusters, key=lambda z: z[2])
        return float(cl[0]), float(cl[1])

    u = su / sw
    v = sv / sw
    if not np.isfinite(u):
        u = 0.0
    if not np.isfinite(v):
        v = 0.0
    return float(u), float(v)
