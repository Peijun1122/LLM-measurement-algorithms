import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

_N = 32
_R = 9
_SIG = 8.0

_coord = np.arange(_N, dtype=float) - (_N - 1) / 2.0
_yy, _xx = np.meshgrid(_coord, _coord, indexing='ij')
_r = np.sqrt(_xx * _xx + _yy * _yy)
_taper = np.clip((_N / 2.0 - _r) / (0.20 * _N), 0.0, 1.0)
_W = np.exp(-(_xx * _xx + _yy * _yy) / (2.0 * _SIG * _SIG)) * _taper
_W /= _W.sum()
_VARX = float((_W * _xx * _xx).sum())
_VARY = float((_W * _yy * _yy).sum())
_VAR = 0.5 * (_VARX + _VARY)

_ay = np.array([-1.0, 0.0, 1.0])
_gy, _gx = np.meshgrid(_ay, _ay, indexing='ij')
_DES = np.stack([
    np.ones(9), _gx.ravel(), _gy.ravel(),
    (_gx * _gx).ravel(), (_gx * _gy).ravel(), (_gy * _gy).ravel()
], axis=1)
_PINV = np.linalg.pinv(_DES)


def _p3(left, middle, right):
    d = left - 2.0 * middle + right
    if d >= -1e-15:
        return 0.0
    return float(np.clip(0.5 * (left - right) / d, -0.75, 0.75))


def _subpixel(corr, py, px):
    v = corr[py - 1:py + 2, px - 1:px + 2].ravel()
    co = _PINV @ v
    bx, by = co[1], co[2]
    qxx, qxy, qyy = co[3], co[4], co[5]
    det = 4.0 * qxx * qyy - qxy * qxy

    if qxx < -1e-12 and qyy < -1e-12 and det > 1e-12:
        H = np.array([[2.0 * qxx, qxy], [qxy, 2.0 * qyy]])
        try:
            dx, dy = np.linalg.solve(H, -np.array([bx, by]))
        except np.linalg.LinAlgError:
            dx = dy = 9.0
        if np.isfinite(dx) and np.isfinite(dy) and abs(dx) < 0.75 and abs(dy) < 0.75:
            return float(dx), float(dy)

    dx = _p3(corr[py, px - 1], corr[py, px], corr[py, px + 1])
    dy = _p3(corr[py - 1, px], corr[py, px], corr[py + 1, px])
    return float(dx), float(dy)


def _patch_peak(C, D, cy, cx):
    sy = int(round(cy - (_N - 1) / 2.0))
    sx = int(round(cx - (_N - 1) / 2.0))
    P = C[sy:sy + _N, sx:sx + _N]
    if P.shape != (_N, _N):
        return 0.0, 0.0, -1.0

    y0, x0 = sy - _R, sx - _R
    Q = D[y0:y0 + _N + 2 * _R, x0:x0 + _N + 2 * _R]
    if Q.shape != (_N + 2 * _R, _N + 2 * _R):
        return 0.0, 0.0, -1.0

    WP = _W * P
    meanA = float(WP.sum())
    varA = float((_W * (P - meanA) ** 2).sum())
    if varA < 1e-12:
        return 0.0, 0.0, -1.0

    win = sliding_window_view(Q, (_N, _N))
    win2 = sliding_window_view(Q * Q, (_N, _N))

    pair = np.stack([WP.ravel(), _W.ravel()], axis=1)
    sums = np.tensordot(win, pair, axes=([2, 3], [0, 1]))
    sumPB = sums[..., 0]
    meanB = sums[..., 1]
    meanB2 = np.tensordot(win2, _W, axes=([2, 3], [0, 1]))

    varB = np.maximum(meanB2 - meanB * meanB, 0.0)
    num = sumPB - meanA * meanB
    corr = num / (np.sqrt(varA * varB) + 1e-12)

    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    peak = float(corr[py, px])

    if py <= 0 or px <= 0 or py >= 2 * _R or px >= 2 * _R:
        return 0.0, 0.0, -1.0

    dx, dy = _subpixel(corr, py, px)
    u = float(px - _R) + dx
    v = float(py - _R) + dy
    quality = max(peak, 0.0)
    return u, v, quality


def _quadratic_fit(x, y, vals, base_w):
    # Scaled design matrix; x/y are offsets in pixels.
    X = x / 10.0
    Y = y / 10.0
    Bmat = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], axis=1)

    w = np.maximum(base_w, 0.0).copy()
    if w.sum() < 1e-12:
        mean_v = vals.mean(axis=0)
        co = np.zeros((6, 2), dtype=float)
        co[0] = mean_v
        return co

    co = None
    for it in range(4):
        sw = np.sqrt(w)
        A = Bmat * sw[:, None]
        Z = vals * sw[:, None]
        co, _, _, _ = np.linalg.lstsq(A, Z, rcond=None)

        if it == 3:
            break
        res = vals - Bmat @ co
        rr = np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2)
        med = float(np.median(rr))
        tau = max(med, 0.055)
        robust = 1.0 / (1.0 + (rr / (2.1 * tau)) ** 2)
        w = np.maximum(base_w, 0.0) * robust

    return co


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Remove the median camera background, then retain the particle band.
    RA = A - G
    RB = B - G
    C = nd.gaussian_filter(RA, 0.55, mode='nearest') - nd.gaussian_filter(RA, 5.0, mode='nearest')
    D = nd.gaussian_filter(RB, 0.55, mode='nearest') - nd.gaussian_filter(RB, 5.0, mode='nearest')

    offsets = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
    centers = 63.5

    uu = np.zeros(25, dtype=float)
    vv = np.zeros(25, dtype=float)
    qq = np.full(25, -1.0, dtype=float)
    ox = np.zeros(25, dtype=float)
    oy = np.zeros(25, dtype=float)

    k = 0
    for dy_off in offsets:
        for dx_off in offsets:
            ox[k] = dx_off
            oy[k] = dy_off
            u, v, q = _patch_peak(C, D, centers + dy_off, centers + dx_off)
            uu[k] = u
            vv[k] = v
            qq[k] = q
            k += 1

    valid = qq >= 0.0
    qbase = np.where(valid, (0.025 + np.clip(qq, 0.0, 1.0)) ** 2, 0.0)
    spatial = np.exp(-(ox * ox + oy * oy) / (2.0 * 18.0 * 18.0))
    base_w = qbase * spatial

    vals = np.stack([uu, vv], axis=1)
    co = _quadratic_fit(ox, oy, vals, base_w)

    u0 = float(co[0, 0])
    v0 = float(co[0, 1])

    # Each correlation peak is the window-weighted displacement.  Remove its
    # Gaussian curvature blur, then add the variance of the requested 10x10 mean.
    cu = co[3, 0] + co[5, 0]
    cv = co[3, 1] + co[5, 1]
    scale_corr = -_VAR / 100.0 + 8.25 / 100.0
    du = float(np.clip(scale_corr * cu, -0.60, 0.60))
    dv = float(np.clip(scale_corr * cv, -0.60, 0.60))

    u0 += du
    v0 += dv

    if not np.isfinite(u0):
        u0 = 0.0
    if not np.isfinite(v0):
        v0 = 0.0

    return float(u0), float(v0)
