import numpy as np
from scipy import ndimage as nd

BIG = 64
SMALL = 48
OFF = 8
C_BIG = 31.5
C_SMALL = 23.5
SEARCH = 18

_YB, _XB = np.mgrid[:BIG, :BIG].astype(float)
_R2B = (_XB - C_BIG) ** 2 + (_YB - C_BIG) ** 2
_WCORR = np.exp(-_R2B / (2.0 * 8.0 ** 2))

_Y, _X = np.mgrid[:SMALL, :SMALL].astype(float)
_x = (_X - C_SMALL) / 10.0
_y = (_Y - C_SMALL) / 10.0
_R2 = (_X - C_SMALL) ** 2 + (_Y - C_SMALL) ** 2

_W0 = np.exp(-_R2 / (2.0 * 5.5 ** 2))
_W1 = np.exp(-_R2 / (2.0 * 9.0 ** 2))
_W7 = np.exp(-_R2 / (2.0 * 7.5 ** 2))

# zero-padded 128 grid for candidate correlation without circular wrap
FULL = 128
CEN = FULL // 2


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if (not np.isfinite(d)) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _pre(X):
    return X - nd.grey_opening(nd.gaussian_filter(X, 0.7), size=5)


def _clip(t):
    s = 0.5 * float(np.percentile(t, 99.0)) + 1e-6
    return s * np.arcsinh(t / s)


def _cands(A64, B64, k=3):
    a = (A64 - A64.mean()) * _WCORR
    b = B64 - B64.mean()
    FA = np.zeros((FULL, FULL), float)
    FB = np.zeros((FULL, FULL), float)
    FA[32:96, 32:96] = a
    FB[32:96, 32:96] = b
    c = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(FA)) * np.fft.rfft2(FB),
                       s=(FULL, FULL))
    ).real

    R = SEARCH
    S = c[CEN - R:CEN + R + 1, CEN - R:CEN + R + 1]
    smax = float(S.max())
    if (not np.isfinite(smax)) or smax <= 0.0:
        return [(0.0, 0.0)]

    mx = nd.maximum_filter(S, size=3)
    pk = (S == mx) & (S > 0.45 * smax)
    pk[[0, -1], :] = False
    pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk)
    out = []
    if len(ii):
        order = np.argsort(-S[ii, jj])[:k]
        for o in order:
            i = int(ii[o]); j = int(jj[o])
            u = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
            v = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
            if all((u - p[0]) ** 2 + (v - p[1]) ** 2 > 0.6 ** 2 for p in out):
                out.append((float(u), float(v)))
            if len(out) >= k:
                break
    if not out:
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        out.append((float(j - R), float(i - R)))
    return out


def _make_stages(A48, B64):
    stages = []
    for sg, its, sp in ((1.5, 5, 6.0), (0.8, 5, 5.5), (0.0, 5, 5.5)):
        if sg > 0.0:
            a = nd.gaussian_filter(A48, sg, mode='nearest')
            b = nd.gaussian_filter(B64, sg, mode='nearest')
        else:
            a = A48; b = B64
        gy, gx = np.gradient(a)
        cb = nd.spline_filter(b, 3, mode='nearest')
        stages.append((a, gx, gy, cb, its, sp))
    return stages


def _single_stage(A48, B64, sp=7.5, its=5):
    gy, gx = np.gradient(A48)
    cb = nd.spline_filter(B64, 3, mode='nearest')
    return (A48, gx, gy, cb, its, sp)


def _lk(p, stages):
    p = np.array(p, float)
    for a, ax, ay, cb, its, sp in stages:
        w0 = np.exp(-_R2 / (2.0 * sp * sp))
        sw0 = float(w0.sum()) + 1e-12
        for _ in range(its):
            U = p[0] + p[1] * _x + p[2] * _y
            V = p[3] + p[4] * _x + p[5] * _y
            yy = _Y + V + OFF
            xx = _X + U + OFF
            bw = nd.map_coordinates(cb, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a
            ins = (yy >= 0.0) & (yy <= BIG - 1.0) & \
                  (xx >= 0.0) & (xx <= BIG - 1.0)
            sc = np.sqrt(float((w0 * r * r).sum()) / sw0) + 1e-9
            w = (w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()

            J = np.stack([gx, gx * _x, gx * _y,
                          gy, gy * _x, gy * _y], -1).reshape(-1, 6)
            H = J.T @ (J * w[:, None])
            H += np.eye(6) * (1e-4 * float(np.trace(H)) + 1e-12)
            try:
                dp = -np.linalg.solve(H, J.T @ (w * r.ravel()))
            except np.linalg.LinAlgError:
                break
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[3] = np.clip(dp[3], -1.2, 1.2)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.55, 0.55)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1.2e-3:
                break
    return p


def _cost(A48, cbB, p, W):
    U = p[0] + p[1] * _x + p[2] * _y
    V = p[3] + p[4] * _x + p[5] * _y
    yy = _Y + V + OFF
    xx = _X + U + OFF
    bw = nd.map_coordinates(cbB, [yy, xx], order=3,
                            mode='nearest', prefilter=False)
    ins = (yy >= 0.0) & (yy <= BIG - 1.0) & \
          (xx >= 0.0) & (xx <= BIG - 1.0)
    ww = W * ins
    sw = float(ww.sum())
    if sw <= 1e-12:
        return 1e9
    r = bw - A48
    sc = np.sqrt(float((ww * A48 * A48).sum()) / sw) + 1e-9
    return float((ww * np.log1p((r / (2.0 * sc)) ** 2)).sum() / sw)


def _one(A64, B64):
    A48 = A64[OFF:OFF + SMALL, OFF:OFF + SMALL]
    cands = _cands(A64, B64)
    stages = _make_stages(A48, B64)
    cbB = nd.spline_filter(B64, 3, mode='nearest')

    best = None
    for u0, v0 in cands:
        p0 = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
        p = _lk(p0, stages)
        if not np.all(np.isfinite(p)):
            continue
        e = _cost(A48, cbB, p, _W0) + _cost(A48, cbB, p, _W1)
        if best is None or e < best[0] - 1e-9:
            best = (e, p)
    if best is None:
        return np.zeros(2)
    p = best[1]

    q = _lk(p.copy(), (_single_stage(A48, B64, 7.5, 5),))
    d = np.hypot(q[0] - p[0], q[3] - p[3])
    kblend = np.exp(-(d / 0.05) ** 2)
    return np.array([kblend * q[0] + (1.0 - kblend) * p[0],
                     kblend * q[3] + (1.0 - kblend) * p[3]])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    A64 = _pre(A[32:96, 32:96])
    B64 = _pre(B[32:96, 32:96])

    r1 = _one(A64, B64)
    r2 = _one(_clip(A64), _clip(B64))
    out = 0.5 * (r1 + r2)
    if not np.all(np.isfinite(out)):
        out = np.zeros(2)
    return float(out[0]), float(out[1])
