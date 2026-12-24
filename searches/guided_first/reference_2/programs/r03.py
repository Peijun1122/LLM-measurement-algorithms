import numpy as np
from scipy import ndimage as nd
from scipy import signal

_N = 32
_R = 9
_SIG = 6.5


def _weight(n, sig):
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    x = xx - c
    y = yy - c
    w = np.exp(-(x * x + y * y) / (2.0 * sig * sig))
    border = np.minimum.reduce([yy, n - 1.0 - yy, xx, n - 1.0 - xx])
    w *= np.clip(border / (0.14 * n), 0.0, 1.0)
    w /= w.sum()
    var = float((w * x * x).sum())
    return w, var


_W, _VAR = _weight(_N, _SIG)

_ay = np.array([-1.0, 0.0, 1.0])
_gy, _gx = np.meshgrid(_ay, _ay, indexing='ij')
_DES = np.stack([
    np.ones(9), _gx.ravel(), _gy.ravel(),
    (_gx * _gx).ravel(), (_gx * _gy).ravel(), (_gy * _gy).ravel()
], axis=1)
_PINV = np.linalg.pinv(_DES)


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-15:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _subpixel(C, py, px):
    ny, nx = C.shape
    if py <= 0 or px <= 0 or py >= ny - 1 or px >= nx - 1:
        return 0.0, 0.0
    V = C[py - 1:py + 2, px - 1:px + 2]
    c0 = float(C[py, px])

    if np.all(V > 1e-5) and c0 > 1e-5:
        co = _PINV @ np.log(V).ravel()
        bx, by = co[1], co[2]
        qxx, qxy, qyy = co[3], co[4], co[5]
        det = 4.0 * qxx * qyy - qxy * qxy
        if qxx < -1e-9 and qyy < -1e-9 and det > 1e-12:
            H = np.array([[2.0 * qxx, qxy], [qxy, 2.0 * qyy]])
            try:
                dx, dy = np.linalg.solve(H, -np.array([bx, by]))
            except np.linalg.LinAlgError:
                dx = dy = 9.0
            if np.isfinite(dx) and np.isfinite(dy) and abs(dx) < 0.85 and abs(dy) < 0.85:
                return float(dx), float(dy)

    dx = _p3(C[py, px - 1], c0, C[py, px + 1])
    dy = _p3(C[py - 1, px], c0, C[py + 1, px])
    return dx, dy


def _patch_peak(C, D, top, left):
    P = C[top:top + _N, left:left + _N]
    if P.shape != (_N, _N):
        return 0.0, 0.0, -1.0

    y0, x0 = top - _R, left - _R
    Q = D[y0:y0 + _N + 2 * _R, x0:x0 + _N + 2 * _R]
    if Q.shape != (_N + 2 * _R, _N + 2 * _R):
        return 0.0, 0.0, -1.0

    mP = float((_W * P).sum())
    P0 = P - mP
    WP = _W * P0
    varP = float((_W * P0 * P0).sum())

    if varP < 1e-10:
        return 0.0, 0.0, -1.0

    num = signal.correlate(Q, WP, mode='valid', method='auto')
    mQ = signal.correlate(Q, _W, mode='valid', method='auto')
    mQ2 = signal.correlate(Q * Q, _W, mode='valid', method='auto')
    varQ = np.maximum(mQ2 - mQ * mQ, 0.0)

    corr = num / (np.sqrt(varP * varQ) + 1e-10)

    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    peak = float(corr[py, px])
    if py <= 0 or px <= 0 or py >= corr.shape[0] - 1 or px >= corr.shape[1] - 1:
        return float(px - _R), float(py - _R), -1.0

    dx, dy = _subpixel(corr, py, px)
    u = float(px - _R) + dx
    v = float(py - _R) + dy
    return u, v, peak


def _quad_fit(ox, oy, vals, base_w):
    X = ox / 10.0
    Y = oy / 10.0
    B = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], axis=1)
    w = np.maximum(base_w, 0.0).copy()

    if w.sum() < 1e-12:
        co = np.zeros((6, 2), dtype=float)
        ok = base_w >= 0
        co[0] = vals[ok].mean(axis=0) if ok.any() else 0.0
        return co

    co = None
    for it in range(4):
        sw = np.sqrt(w)
        co, _, _, _ = np.linalg.lstsq(B * sw[:, None], vals * sw[:, None], rcond=None)
        if it == 3:
            break
        res = vals - B @ co
        rr = np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2)
        tau = max(float(np.median(rr)), 0.08)
        rob = 1.0 / (1.0 + (rr / (2.2 * tau)) ** 2)
        w = np.maximum(base_w, 0.0) * rob

    return co


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    RA = A - G
    RB = B - G

    # Retain the 2-3 pixel particle band and reject slowly varying residuals.
    C = nd.gaussian_filter(RA, 0.6, mode='nearest') - nd.gaussian_filter(RA, 4.0, mode='nearest')
    D = nd.gaussian_filter(RB, 0.6, mode='nearest') - nd.gaussian_filter(RB, 4.0, mode='nearest')

    base = (128 - _N) // 2
    offs = np.array([-22.0, 0.0, 22.0])

    ox = np.zeros(9, dtype=float)
    oy = np.zeros(9, dtype=float)
    uu = np.zeros(9, dtype=float)
    vv = np.zeros(9, dtype=float)
    qq = np.full(9, -1.0, dtype=float)

    k = 0
    for dy in offs:
        for dx in offs:
            ox[k] = dx
            oy[k] = dy
            top = base + int(round(dy))
            left = base + int(round(dx))
            u, v, q = _patch_peak(C, D, top, left)
            uu[k] = u
            vv[k] = v
            qq[k] = q
            k += 1

    valid = qq > 0.02
    qclip = np.clip(qq, 0.0, 1.0)
    spatial = np.exp(-(ox * ox + oy * oy) / (2.0 * 32.0 * 32.0))
    base_w = np.where(valid, (0.03 + qclip) ** 2 * spatial, 0.0)

    vals = np.stack([uu, vv], axis=1)
    co = _quad_fit(ox, oy, vals, base_w)

    u0 = float(co[0, 0])
    v0 = float(co[0, 1])

    # Correlation peaks report a Gaussian-window-average of the field.
    # Convert to the mean over the requested central 10x10 block.
    cu = co[3, 0] + co[5, 0]
    cv = co[3, 1] + co[5, 1]
    fac = (8.25 - _VAR) / 100.0
    u0 += float(np.clip(fac * cu, -0.8, 0.8))
    v0 += float(np.clip(fac * cv, -0.8, 0.8))

    if not np.isfinite(u0):
        u0 = 0.0
    if not np.isfinite(v0):
        v0 = 0.0
    return u0, v0
