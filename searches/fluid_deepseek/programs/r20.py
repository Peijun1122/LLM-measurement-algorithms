import numpy as np
from scipy import ndimage as nd

NA = 48
NB = 96
OFF = 24
B64_OFF = 16
FULL = 128
PAD = 16
FC = 64
RSEARCH = 20

_YA, _XA = np.mgrid[:NA, :NA].astype(float)
_DX = _XA - 23.5
_DY = _YA - 23.5
_x = _DX / 10.0
_y = _DY / 10.0
_R2 = _DX * _DX + _DY * _DY

_SAFE = (np.abs(_DX) <= 11.6) & (np.abs(_DY) <= 11.6)
_WCORR = np.exp(-_R2 / (2.0 * 5.5 ** 2)) * _SAFE
_WCORR_SUM = float(_WCORR.sum()) + 1e-12

_WCORE = np.exp(-_R2 / (2.0 * 4.5 ** 2)) * _SAFE
_WCOST = (0.5 * np.exp(-_R2 / (2.0 * 4.0 ** 2)) +
          0.5 * np.exp(-_R2 / (2.0 * 7.0 ** 2))) * _SAFE
_WWIDE1 = np.exp(-_R2 / (2.0 * 6.0 ** 2))
_WWIDE2 = np.exp(-_R2 / (2.0 * 5.5 ** 2))
_WWREF = np.exp(-_R2 / (2.0 * 6.5 ** 2))


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if (not np.isfinite(d)) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _pre(X):
    return X - nd.grey_opening(nd.gaussian_filter(X, 0.7), size=5)


def _cands(A48, B64, k=4):
    ma = float((_WCORR * A48).sum() / _WCORR_SUM)
    a = (A48 - ma) * _WCORR
    b = B64 - float(B64.mean())

    FA = np.zeros((FULL, FULL), float)
    FB = np.zeros((FULL, FULL), float)
    FA[PAD + 8:PAD + 8 + NA, PAD + 8:PAD + 8 + NA] = a
    FB[PAD:PAD + 64, PAD:PAD + 64] = b

    c = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(FA)) * np.fft.rfft2(FB),
                      s=(FULL, FULL))
    ).real

    R = RSEARCH
    S = c[FC - R:FC + R + 1, FC - R:FC + R + 1]
    smax = float(S.max())
    if (not np.isfinite(smax)) or smax <= 1e-9:
        return [(0.0, 0.0)]

    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.30 * smax)
    pk[[0, -1], :] = False
    pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk)
    out = []
    if len(ii):
        order = np.argsort(-S[ii, jj])
        for o in order:
            i = int(ii[o]); j = int(jj[o])
            u = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
            v = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
            if all((u - q[0]) ** 2 + (v - q[1]) ** 2 > 0.9 ** 2
                   for q in out):
                out.append((float(u), float(v)))
            if len(out) >= k:
                break
    if not out:
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        out.append((float(j - R), float(i - R)))
    return out


def _make_stages(A48, B96):
    stages = []
    raw = None
    for blur, W in ((1.5, _WWIDE1), (0.8, _WWIDE2), (0.0, _WCORE)):
        if blur > 0.0:
            a = nd.gaussian_filter(A48, blur, mode='nearest')
            b = nd.gaussian_filter(B96, blur, mode='nearest')
        else:
            a = A48
            b = B96
        gy, gx = np.gradient(a)
        cb = nd.spline_filter(b, 3, mode='nearest')
        stages.append((a, gx, gy, cb, W, 5))
        if blur == 0.0:
            raw = (a, gx, gy, cb)
    return stages, raw


def _lk(p, stages):
    p = np.array(p, float)
    for a, ax, ay, cb, W, its in stages:
        sw0 = float(W.sum()) + 1e-12
        for _ in range(its):
            U = p[0] + p[1] * _x + p[2] * _y
            V = p[3] + p[4] * _x + p[5] * _y
            yy = _YA + V + OFF
            xx = _XA + U + OFF
            bw = nd.map_coordinates(cb, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            ins = (yy >= 0.0) & (yy <= NB - 1.0) & \
                  (xx >= 0.0) & (xx <= NB - 1.0)
            wi = W * ins
            sw = float(wi.sum()) + 1e-12
            sc = np.sqrt(float((wi * r * r).sum()) / sw) + 1e-9
            w = (wi / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()

            J = np.stack([gx, gx * _x, gx * _y,
                          gy, gy * _x, gy * _y], -1).reshape(-1, 6)
            H = J.T @ (J * w[:, None])
            H += np.eye(6) * (1e-4 * float(np.trace(H)) + 1e-12)
            try:
                dp = -np.linalg.solve(H, J.T @ (w * r.ravel()))
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[3] = np.clip(dp[3], -1.2, 1.2)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.55, 0.55)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1.0e-3:
                break
    return p


def _warp(p, cb):
    U = p[0] + p[1] * _x + p[2] * _y
    V = p[3] + p[4] * _x + p[5] * _y
    yy = _YA + V + OFF
    xx = _XA + U + OFF
    return nd.map_coordinates(cb, [yy, xx], order=3,
                              mode='nearest', prefilter=False)


def _cost(A48, cb, p, W):
    bw = _warp(p, cb)
    yy = _YA + (p[3] + p[4] * _x + p[5] * _y) + OFF
    xx = _XA + (p[0] + p[1] * _x + p[2] * _y) + OFF
    ins = (yy >= 0.0) & (yy <= NB - 1.0) & \
          (xx >= 0.0) & (xx <= NB - 1.0)
    ww = W * ins
    sw = float(ww.sum())
    if sw <= 1e-12:
        return 1e9
    r = bw - A48
    sc = np.sqrt(float((ww * A48 * A48).sum()) / sw) + 1e-9
    v = float((ww * np.log1p((r / (2.0 * sc)) ** 2)).sum() / sw)
    return v if np.isfinite(v) else 1e9


def _one(A48, B96, B64):
    stages, raw = _make_stages(A48, B96)
    cb = stages[-1][3]

    modes = []
    for u0, v0 in _cands(A48, B64):
        p0 = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
        p = _lk(p0, stages)
        if not np.all(np.isfinite(p)):
            continue
        if np.hypot(p[0], p[3]) > 28.0:
            continue
        if np.max(np.abs(p[[1, 2, 4, 5]])) > 6.0:
            continue
        e = _cost(A48, cb, p, _WCOST)
        if np.isfinite(e):
            modes.append((e, p))

    if not modes:
        return np.zeros(2, float)

    modes.sort(key=lambda z: z[0])

    clusters = []
    for e, p in modes:
        u = float(p[0]); v = float(p[3])
        found = False
        for cl in clusters:
            q = cl[1]
            if np.hypot(u - q[0], v - q[3]) < 0.22:
                if e < cl[0]:
                    cl[0] = e
                    cl[1] = p
                found = True
                break
        if not found:
            clusters.append([e, p])

    cmin = min(cl[0] for cl in clusters)
    tau = 0.02
    weights = np.array([np.exp(-max(0.0, cl[0] - cmin) / tau)
                        for cl in clusters], float)
    weights[weights < 0.02] = 0.0
    sw = float(weights.sum())
    if sw <= 1e-12:
        weights[:] = 0.0
        weights[0] = 1.0
        sw = 1.0
    weights /= sw

    u = float(sum(w * cl[1][0] for w, cl in zip(weights, clusters)))
    v = float(sum(w * cl[1][3] for w, cl in zip(weights, clusters)))

    # wide support only when one central mode dominates and agrees with the core fit
    if float(weights.max()) > 0.88:
        best_p = clusters[int(np.argmax(weights))][1]
        araw, ax, ay, cbraw = raw
        wide_stage = (araw, ax, ay, cbraw, _WWREF, 5)
        q = _lk(best_p.copy(), (wide_stage,))
        if np.all(np.isfinite(q)):
            d = np.hypot(q[0] - u, q[3] - v)
            k = float(np.exp(-(d / 0.30) ** 2))
            if k > 0.02:
                u = k * float(q[0]) + (1.0 - k) * u
                v = k * float(q[3]) + (1.0 - k) * v

    return np.array([u, v], float)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    A64 = _pre(A[32:96, 32:96] - G[32:96, 32:96])
    B96 = _pre(B[16:112, 16:112] - G[16:112, 16:112])
    A48 = A64[8:56, 8:56]
    B64 = B96[B64_OFF:B64_OFF + 64, B64_OFF:B64_OFF + 64]

    if (not np.all(np.isfinite(A48))) or (not np.all(np.isfinite(B96))):
        return 0.0, 0.0

    r1 = _one(A48, B96, B64)

    s = 0.5 * float(np.percentile(A48, 99.0)) + 1e-6
    if (not np.isfinite(s)) or s <= 1e-6:
        s = 1e-6
    Ac = s * np.arcsinh(A48 / s)
    Bc = s * np.arcsinh(B96 / s)
    # compression changes the candidate image too, keeping B64 aligned
    B64c = s * np.arcsinh(B64 / s)
    r2 = _one(Ac, Bc, B64c)

    out = 0.5 * (r1 + r2)
    if not np.all(np.isfinite(out)):
        if np.all(np.isfinite(r1)):
            out = r1
        elif np.all(np.isfinite(r2)):
            out = r2
        else:
            out = np.zeros(2, float)

    return float(np.clip(out[0], -30.0, 30.0)), \
           float(np.clip(out[1], -30.0, 30.0))
