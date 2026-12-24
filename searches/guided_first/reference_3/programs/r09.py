import numpy as np
from scipy import ndimage as nd

_C0 = 63.5
_YY, _XX = np.mgrid[:128, :128].astype(float)
_WIN = {}


def _get_win(P):
    w = _WIN.get(P)
    if w is None:
        h = np.hanning(P)
        w = np.outer(h, h)
        _WIN[P] = w
    return w


def _par(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _patch_res(A, B, cy, cx, P, R):
    h = P // 2
    sy, sx = cy - h, cx - h
    if sy < 0 or sx < 0 or sy + P > A.shape[0] or sx + P > A.shape[1]:
        return 0.0, 0.0, 0.0

    pa = A[sy:sy + P, sx:sx + P]
    pb = B[sy:sy + P, sx:sx + P]
    win = _get_win(P)

    a = (pa - float(pa.mean())) * win
    b = (pb - float(pb.mean())) * win
    ea = float((a * a).sum())
    eb = float((b * b).sum())
    if ea <= 1e-12 or eb <= 1e-12:
        return 0.0, 0.0, 0.0

    N = 1
    need = P + 2 * R + 2
    while N < need:
        N <<= 1

    ap = np.zeros((N, N), float)
    bp = np.zeros((N, N), float)
    ap[:P, :P] = a
    bp[:P, :P] = b

    Fa = np.fft.rfft2(ap)
    Fb = np.fft.rfft2(bp)
    C = np.fft.irfft2(np.conj(Fa) * Fb, s=(N, N))

    idx = np.r_[np.arange(0, R + 1), np.arange(N - R, N)]
    sgn = np.r_[np.arange(0, R + 1), np.arange(-R, 0)]
    S = C[np.ix_(idx, idx)]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    dy = int(sgn[iy])
    dx = int(sgn[ix])

    if abs(dy) >= R or abs(dx) >= R:
        return 0.0, 0.0, 0.0

    mval = float(C[dy % N, dx % N])
    if mval <= 0.0:
        return 0.0, 0.0, 0.0

    fy = _par(C[(dy - 1) % N, dx % N], mval,
              C[(dy + 1) % N, dx % N])
    fx = _par(C[dy % N, (dx - 1) % N], mval,
              C[dy % N, (dx + 1) % N])

    nc = mval / np.sqrt(ea * eb + 1e-30)
    if not np.isfinite(nc) or nc <= 0.015:
        return 0.0, 0.0, 0.0
    return float(dx + fx), float(dy + fy), float(nc)


def _field(p, X, Y):
    x = (X - _C0) / 10.0
    y = (Y - _C0) / 10.0
    u = (p[0] + p[1] * x + p[2] * y +
         p[3] * x * x + p[4] * x * y + p[5] * y * y)
    v = (p[6] + p[7] * x + p[8] * y +
         p[9] * x * x + p[10] * x * y + p[11] * y * y)
    return u, v


def _basis(x, y, order):
    if order == 2:
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    if order == 1:
        return np.stack([np.ones_like(x), x, y], 1)
    return np.ones((len(x), 1), float)


def _fit_poly(CX, CY, DU, DV, WQ, sigma, order):
    CX = np.asarray(CX, float)
    CY = np.asarray(CY, float)
    DU = np.asarray(DU, float)
    DV = np.asarray(DV, float)
    WQ = np.asarray(WQ, float)
    if len(CX) < 2:
        return None

    dxp = CX - _C0
    dyp = CY - _C0
    r2 = dxp * dxp + dyp * dyp
    base = WQ * np.exp(-r2 / (2.0 * sigma * sigma))
    if not np.isfinite(base).all():
        base = np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0)
    base = np.maximum(base, 0.0)
    if float(base.sum()) < 0.03:
        return None

    npos = int(np.sum(base > 1e-8))
    while order > 0 and npos < (8 if order == 2 else 4):
        order -= 1
    if npos < 2:
        return None

    x = dxp / 10.0
    y = dyp / 10.0
    M = _basis(x, y, order)
    k = M.shape[1]
    if npos < k:
        return None

    w = base.copy()
    coef = None
    for _ in range(4):
        sw = np.sqrt(np.maximum(w, 1e-30))
        Mw = M * sw[:, None]
        Yu = DU * sw
        Yv = DV * sw
        A = Mw.T @ Mw
        tr = float(np.trace(A)) + 1e-12
        A = A + np.eye(k) * (2.5e-4 * tr + 1e-12)
        rhs = Mw.T @ np.column_stack([Yu, Yv])
        try:
            coef = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(Mw, np.column_stack([Yu, Yv]),
                                   rcond=None)[0]
        ru = DU - M @ coef[:, 0]
        rv = DV - M @ coef[:, 1]
        rad = np.hypot(ru, rv)
        sel = base > 1e-9
        if int(sel.sum()) >= 2:
            sc = 1.4826 * float(np.median(rad[sel]))
        else:
            sc = float(np.median(rad))
        sc = max(sc, 0.035)
        w = base / (1.0 + (rad / (2.5 * sc)) ** 2)

    if coef is None or not np.isfinite(coef).all():
        return None
    return coef[:, 0], coef[:, 1], float(base.sum())


def _apply_update(p, cu, cv):
    k = len(cu)
    if k == 6:
        p[0] += cu[0]; p[1] += cu[1]; p[2] += cu[2]
        p[3] += cu[3]; p[4] += cu[4]; p[5] += cu[5]
        p[6] += cv[0]; p[7] += cv[1]; p[8] += cv[2]
        p[9] += cv[3]; p[10] += cv[4]; p[11] += cv[5]
    elif k == 3:
        p[0] += cu[0]; p[1] += cu[1]; p[2] += cu[2]
        p[6] += cv[0]; p[7] += cv[1]; p[8] += cv[2]
    elif k == 1:
        p[0] += cu[0]
        p[6] += cv[0]

    p[0] = float(np.clip(p[0], -12.0, 12.0))
    p[6] = float(np.clip(p[6], -12.0, 12.0))
    for j in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11):
        p[j] = float(np.clip(p[j], -8.0, 8.0))


def estimate(A, B, G):
    A0 = np.asarray(A, float) - np.asarray(G, float)
    B0 = np.asarray(B, float) - np.asarray(G, float)
    A0 -= float(np.median(A0))
    B0 -= float(np.median(B0))
    A0 = nd.gaussian_filter(A0, 0.55, mode='nearest')
    B0 = nd.gaussian_filter(B0, 0.55, mode='nearest')

    # grid offsets, patch size, integer search radius, fit sigma, fit order
    passes = (
        ([-28, -14, 0, 14, 28], 39, 10, 22.0, 2),
        ([-18, -9, 0, 9, 18], 31, 5, 14.0, 2),
        ([-10, -5, 0, 5, 10], 21, 3, 9.0, 2),
        ([-8, -4, 0, 4, 8], 17, 2, 6.0, 1),
    )

    p = np.zeros(12, float)

    for ipass, (offs, P, R, sigma, order) in enumerate(passes):
        if ipass == 0:
            Bw = B0
        else:
            U, V = _field(p, _XX, _YY)
            Bw = nd.map_coordinates(
                B0, [_YY + V, _XX + U], order=3, mode='nearest'
            )

        CX = []
        CY = []
        DU = []
        DV = []
        WQ = []
        for oy in offs:
            for ox in offs:
                cy = 64 + oy
                cx = 64 + ox
                du, dv, q = _patch_res(A0, Bw, cy, cx, P, R)
                if q > 0.0:
                    CX.append(float(cx))
                    CY.append(float(cy))
                    DU.append(du)
                    DV.append(dv)
                    WQ.append(q * q)

        fitted = False
        if len(CX) >= 2:
            res = _fit_poly(CX, CY, DU, DV, WQ, sigma, order)
            if res is not None:
                cu, cv, _ = res
                _apply_update(p, cu, cv)
                fitted = True

        if ipass == 0 and not fitted:
            du, dv, q = _patch_res(A0, B0, 64, 64, 63, 10)
            if q > 0.005:
                p[0] = float(np.clip(du, -12.0, 12.0))
                p[6] = float(np.clip(dv, -12.0, 12.0))

    var10 = ((10.0 * 10.0 - 1.0) / 12.0) / 100.0
    u = p[0] + (p[3] + p[5]) * var10
    v = p[6] + (p[9] + p[11]) * var10
    return float(u), float(v)
