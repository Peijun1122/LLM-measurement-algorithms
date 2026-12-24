import numpy as np
from scipy import ndimage as nd

_N = 128
_CX = 63.5
_NODES = np.array([44.0, 57.0, 70.0, 83.0], float)
_GY = np.clip((np.mgrid[:128, :128][0].astype(float) - 44.0) / 13.0, 0.0, 3.0)
_GX = np.clip((np.mgrid[:128, :128][1].astype(float) - 44.0) / 13.0, 0.0, 3.0)

# Central 10 x 10 pixel evaluation coordinates.
_CY, _CXA = np.mgrid[59:69, 59:69].astype(float)
_CGY = np.clip((_CY - 44.0) / 13.0, 0.0, 3.0)
_CGX = np.clip((_CXA - 44.0) / 13.0, 0.0, 3.0)

_NFFT = 64

# 3x3 quadratic peak-fit basis.
_o = np.arange(-1.0, 2.0)
_OY, _OX = np.meshgrid(_o, _o, indexing='ij')
_dx = _OX.ravel()
_dy = _OY.ravel()
_PB = np.stack(
    [np.ones(9), _dx, _dy, 0.5 * _dx * _dx, _dx * _dy, 0.5 * _dy * _dy],
    axis=1,
)
_PINV = np.linalg.pinv(_PB)


def _make_window(S, sigma):
    c = (S - 1) / 2.0
    yy, xx = np.mgrid[:S, :S].astype(float)
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sigma * sigma))
    return np.sqrt(w), float(w.sum())


def _add_reg(R, idx, coef):
    idx = np.asarray(idx, int)
    coef = np.asarray(coef, float)
    R[np.ix_(idx, idx)] += np.outer(coef, coef)


# Second-difference regularizer on the 4x4 control net.
_RNET = np.zeros((16, 16), float)
for j in range(4):
    for i in range(1, 3):
        _add_reg(_RNET, [j * 4 + i - 1, j * 4 + i, j * 4 + i + 1], [1.0, -2.0, 1.0])
for i in range(4):
    for j in range(1, 3):
        _add_reg(_RNET, [(j - 1) * 4 + i, j * 4 + i, (j + 1) * 4 + i], [1.0, -2.0, 1.0])
for j in range(3):
    for i in range(3):
        _add_reg(
            _RNET,
            [j * 4 + i, j * 4 + i + 1, (j + 1) * 4 + i, (j + 1) * 4 + i + 1],
            [1.0, -1.0, -1.0, 1.0],
        )
_RNET /= float(np.mean(np.diag(_RNET)))

# (window size, Gaussian sigma, search radius, regularization)
_PASSES = (
    (39, 10.5, 10, 0.38),
    (33, 9.0, 6, 0.22),
    (29, 8.0, 4, 0.13),
    (27, 7.2, 3, 0.09),
)
_WINDOWS = [_make_window(S, sg) for S, sg, R, lam in _PASSES]

# Midpoint blend weights for the 4x4 grid, precomputed only for final use.
def _bilinear_eval(grid, gy, gx):
    return nd.map_coordinates(grid, [gy, gx], order=1, mode='nearest')


def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    P = P - nd.gaussian_filter(P, 5.0, mode='nearest')
    P = nd.gaussian_filter(P, 0.50, mode='nearest')
    return P


def _parabola(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _subpixel(C, gy, gx):
    vals = C[gy - 1:gy + 2, gx - 1:gx + 2].ravel()
    co = _PINV @ vals
    gxv, gyv = co[1], co[2]
    hxx, hxy, hyy = co[3], co[4], co[5]
    det = hxx * hyy - hxy * hxy
    if np.isfinite(det) and hxx < -1e-12 and det > 1e-15:
        ox = -(hyy * gxv - hxy * gyv) / det
        oy = -(-hxy * gxv + hxx * gyv) / det
        if np.isfinite(ox) and np.isfinite(oy) and abs(ox) <= 0.85 and abs(oy) <= 0.85:
            return float(np.clip(ox, -0.8, 0.8)), float(np.clip(oy, -0.8, 0.8))
    ox = _parabola(C[gy, gx - 1], C[gy, gx], C[gy, gx + 1])
    oy = _parabola(C[gy - 1, gx], C[gy, gx], C[gy + 1, gx])
    return ox, oy


def _patch_corr(WA, WB, cy, cx, S, sw, wsum, R):
    h = S // 2
    a = WA[cy - h:cy + h + 1, cx - h:cx + h + 1]
    b = WB[cy - h:cy + h + 1, cx - h:cx + h + 1]

    ma = float((a * (sw * sw)).sum() / wsum)
    mb = float((b * (sw * sw)).sum() / wsum)
    a = (a - ma) * sw
    b = (b - mb) * sw
    na = float(np.sqrt((a * a).sum()))
    nb = float(np.sqrt((b * b).sum()))
    if not np.isfinite(na + nb) or na < 1e-9 or nb < 1e-9:
        return 0.0, 0.0, 0.0

    a /= na
    b /= nb

    off = (_NFFT - S) // 2
    ap = np.zeros((_NFFT, _NFFT), float)
    bp = np.zeros((_NFFT, _NFFT), float)
    ap[off:off + S, off:off + S] = a
    bp[off:off + S, off:off + S] = b

    C = np.fft.fftshift(
        np.fft.irfft2(
            np.conj(np.fft.rfft2(ap)) * np.fft.rfft2(bp),
            s=(_NFFT, _NFFT),
        )
    )
    mid = _NFFT // 2
    sub = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    if iy <= 0 or ix <= 0 or iy >= 2 * R or ix >= 2 * R:
        return 0.0, 0.0, 0.0

    peak = float(sub[iy, ix])
    sd = float(sub.std())
    if peak <= 0.0 or sd <= 1e-12:
        return 0.0, 0.0, 0.0
    q = (peak - float(sub.mean())) / sd

    gy = mid - R + iy
    gx = mid - R + ix
    ox, oy = _subpixel(C, gy, gx)
    du = float(ix - R) + ox
    dv = float(iy - R) + oy
    lim = R + 0.7
    return float(np.clip(du, -lim, lim)), float(np.clip(dv, -lim, lim)), float(q)


def _fit_update(dU, dV, wq, lam):
    valid = wq > 0.02
    nval = int(valid.sum())
    if nval == 0:
        return np.zeros(16, float), np.zeros(16, float)
    if nval < 3:
        w0 = wq.copy()
        sw = float(w0.sum())
        if sw <= 1e-9:
            return np.zeros(16, float), np.zeros(16, float)
        mu = float((w0 * dU).sum() / sw)
        mv = float((w0 * dV).sum() / sw)
        return np.full(16, mu, float), np.full(16, mv, float)

    wbase = wq.copy()
    pu = np.zeros(16, float)
    pv = np.zeros(16, float)
    for it in range(3):
        H = lam * _RNET.copy()
        H[np.diag_indices(16)] += wbase + 1e-7
        try:
            pu = np.linalg.solve(H, wbase * dU)
            pv = np.linalg.solve(H, wbase * dV)
        except np.linalg.LinAlgError:
            return np.zeros(16, float), np.zeros(16, float)
        if not (np.all(np.isfinite(pu)) and np.all(np.isfinite(pv))):
            return np.zeros(16, float), np.zeros(16, float)

        res = np.sqrt((dU - pu) ** 2 + (dV - pv) ** 2)
        vv = wq > 0.02
        if int(vv.sum()) < 3:
            break
        sc = max(1.4826 * float(np.median(res[vv])), 0.08)
        rob = 1.0 / (1.0 + (res / (2.4 * sc)) ** 2)
        wbase = wq * rob

    return pu, pv


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    qsl = slice(24, 104)
    sc = float(np.sqrt(0.5 * (np.mean(PA[qsl, qsl] ** 2) + np.mean(PB[qsl, qsl] ** 2))))
    if not np.isfinite(sc) or sc < 1e-10:
        return 0.0, 0.0
    PA /= sc
    PB /= sc

    PAf = nd.spline_filter(PA, order=3, mode='nearest')
    PBf = nd.spline_filter(PB, order=3, mode='nearest')

    Ug = np.zeros((4, 4), float)
    Vg = np.zeros((4, 4), float)

    for pidx, (S, sigma, R, lam) in enumerate(_PASSES):
        sw, wsum = _WINDOWS[pidx]

        Ufull = _bilinear_eval(Ug, _GY, _GX)
        Vfull = _bilinear_eval(Vg, _GY, _GX)
        Ufull = np.clip(Ufull, -9.5, 9.5)
        Vfull = np.clip(Vfull, -9.5, 9.5)

        WA = nd.map_coordinates(
            PAf,
            [np.mgrid[:128, :128][0].astype(float) - 0.5 * Vfull,
             np.mgrid[:128, :128][1].astype(float) - 0.5 * Ufull],
            order=3, mode='nearest', prefilter=False,
        )
        WB = nd.map_coordinates(
            PBf,
            [np.mgrid[:128, :128][0].astype(float) + 0.5 * Vfull,
             np.mgrid[:128, :128][1].astype(float) + 0.5 * Ufull],
            order=3, mode='nearest', prefilter=False,
        )

        dU = np.zeros(16, float)
        dV = np.zeros(16, float)
        WQ = np.zeros(16, float)

        for j in range(4):
            cy = int(_NODES[j])
            for i in range(4):
                cx = int(_NODES[i])
                du, dv, q = _patch_corr(WA, WB, cy, cx, S, sw, wsum, R)
                if q > 1.1:
                    dU[j * 4 + i] = du
                    dV[j * 4 + i] = dv
                    WQ[j * 4 + i] = float(np.clip((q - 1.1) / 2.0, 0.0, 1.4))

        pu, pv = _fit_update(dU, dV, WQ, lam)
        pu = np.clip(pu, -R, R)
        pv = np.clip(pv, -R, R)
        Ug += pu.reshape(4, 4)
        Vg += pv.reshape(4, 4)
        Ug = np.clip(Ug, -9.5, 9.5)
        Vg = np.clip(Vg, -9.5, 9.5)

    uc = _bilinear_eval(Ug, _CGY, _CGX)
    vc = _bilinear_eval(Vg, _CGY, _CGX)
    u_out = float(np.mean(uc))
    v_out = float(np.mean(vc))
    if not (np.isfinite(u_out) and np.isfinite(v_out)):
        return 0.0, 0.0
    return float(np.clip(u_out, -11.0, 11.0)), float(np.clip(v_out, -11.0, 11.0))
