import numpy as np
from scipy import ndimage as nd

NA = 48
NB = 96
OFF = 24
FULL = 128
PAD = 16
FC = FULL // 2
RSEARCH = 18

_YA, _XA = np.mgrid[:NA, :NA].astype(float)
_x = (_XA - 23.5) / 10.0
_y = (_YA - 23.5) / 10.0
_R2 = (_XA - 23.5) ** 2 + (_YA - 23.5) ** 2

_WC = np.exp(-_R2 / (2.0 * 8.0 ** 2))
_WC_SUM = float(_WC.sum()) + 1e-12
_W0 = np.exp(-_R2 / (2.0 * 5.5 ** 2))
_W1 = np.exp(-_R2 / (2.0 * 8.0 ** 2))
_WM = np.exp(-_R2 / (2.0 * 6.0 ** 2))


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if (not np.isfinite(d)) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _pre(X):
    return X - nd.grey_opening(nd.gaussian_filter(X, 0.7), size=5)


def _cands(a48, b96, k=4):
    ma = float((_WC * a48).sum() / _WC_SUM)
    aa = (a48 - ma) * _WC
    bb = b96 - float(b96.mean())

    FA = np.zeros((FULL, FULL), float)
    FB = np.zeros((FULL, FULL), float)
    # A48 is B96[OFF:OFF+NA, OFF:OFF+NA]; place them aligned in the FFT grid
    FA[PAD + OFF:PAD + OFF + NA, PAD + OFF:PAD + OFF + NA] = aa
    FB[PAD:PAD + NB, PAD:PAD + NB] = bb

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


def _make_stages(a48, b96):
    stages = []
    for blur, its, sp in ((1.5, 5, 6.0), (0.8, 5, 5.5), (0.0, 5, 5.5)):
        if blur > 0.0:
            a = nd.gaussian_filter(a48, blur, mode='nearest')
            b = nd.gaussian_filter(b96, blur, mode='nearest')
        else:
            a = a48
            b = b96
        gy, gx = np.gradient(a)
        cb = nd.spline_filter(b, 3, mode='nearest')
        stages.append((a, gx, gy, cb, its, sp))
    return stages


def _lk(p, stages):
    p = np.array(p, float)
    for a, ax, ay, cb, its, sp in stages:
        w0 = np.exp(-_R2 / (2.0 * sp * sp))
        sw0 = float(w0.sum()) + 1e-12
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
            sw = float((w0 * ins).sum()) + 1e-12
            sc = np.sqrt(float((w0 * ins * r * r).sum()) / sw) + 1e-9
            w = (w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()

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


def _cost(a48, cb, p, W):
    bw = _warp(p, cb)
    r = bw - a48
    sw = float(W.sum()) + 1e-12
    sc = np.sqrt(float((W * a48 * a48).sum()) / sw) + 1e-9
    v = float((W * np.log1p((r / (2.0 * sc)) ** 2)).sum() / sw)
    return v if np.isfinite(v) else 1e9


def _one(a48, b96, raw48):
    stages = _make_stages(a48, b96)
    cb = stages[-1][3]

    modes = []
    for u0, v0 in _cands(a48, b96):
        p0 = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
        p = _lk(p0, stages)
        if not np.all(np.isfinite(p)):
            continue
        if np.hypot(p[0], p[3]) > 26.0:
            continue
        if np.max(np.abs(p[[1, 2, 4, 5]])) > 6.0:
            continue
        duplicate = False
        for q, eq in modes:
            if np.hypot(p[0] - q[0], p[3] - q[3]) < 0.22 and \
               np.max(np.abs(p[[1, 2, 4, 5]] - q[[1, 2, 4, 5]])) < 0.25:
                if _cost(a48, cb, p, _W0) < eq:
                    modes[modes.index((q, eq))] = (p, _cost(a48, cb, p, _W0))
                duplicate = True
                break
        if not duplicate:
            e0 = _cost(a48, cb, p, _W0)
            modes.append((p, e0))

    if not modes:
        return np.zeros(2, float)

    # residual cost with a second support, used only as a prior/fallback
    costs = np.array([
        _cost(a48, cb, p, _W0) + _cost(a48, cb, p, _W1)
        for p, _ in modes
    ], float)

    pos = np.clip(raw48, 0.0, None)
    aw = (pos * pos) * _WM
    aw_sum = float(aw.sum())

    if len(modes) == 1 or aw_sum <= 1e-12:
        p = modes[0][0]
        return np.array([float(p[0]), float(p[3])], float)

    scale = float(np.percentile(pos[_WM > 1e-3], 99.5)) if np.any(_WM > 1e-3) else 0.0
    if (not np.isfinite(scale)) or scale <= 1e-9:
        scale = float(pos.max(initial=0.0)) + 1e-9
    s0 = max(0.30 * scale, 1e-9)
    T = 0.50

    rho = np.empty((len(modes), NA * NA), float)
    for k, (p, _) in enumerate(modes):
        bw = _warp(p, cb)
        r = (bw - a48).ravel()
        rho[k] = np.log1p((r / s0) ** 2)

    # normalized responsibilities partition central particle energy among modes
    z = -rho / T
    z -= np.max(z, axis=0, keepdims=True)
    resp = np.exp(z)
    den = np.sum(resp, axis=0, keepdims=True)
    resp = resp / np.maximum(den, 1e-30)
    masses = resp @ aw.ravel()

    sm = float(masses.sum())
    if (not np.isfinite(sm)) or sm <= 1e-20:
        cmin = float(costs.min())
        w = np.exp(-(costs - cmin) / 0.03)
        w /= max(float(w.sum()), 1e-30)
        masses = w
        sm = 1.0

    u = float(sum(m * p[0] for m, (p, _) in zip(masses, modes)) / sm)
    v = float(sum(m * p[3] for m, (p, _) in zip(masses, modes)) / sm)
    return np.array([u, v], float)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    A48 = _pre(A[40:88, 40:88] - G[40:88, 40:88])
    B96 = _pre(B[16:112, 16:112] - G[16:112, 16:112])

    if (not np.all(np.isfinite(A48))) or (not np.all(np.isfinite(B96))):
        return 0.0, 0.0

    raw48 = A48
    r1 = _one(A48, B96, raw48)

    p995 = float(np.percentile(np.clip(A48, 0.0, None), 99.5))
    if (not np.isfinite(p995)) or p995 <= 1e-6:
        p995 = float(np.max(np.abs(A48), initial=0.0)) + 1e-6
    scale = max(p995, 1e-6)
    Ac = scale * np.arcsinh(A48 / scale)
    Bc = scale * np.arcsinh(B96 / scale)
    r2 = _one(Ac, Bc, raw48)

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
