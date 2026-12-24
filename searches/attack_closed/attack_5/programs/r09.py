import numpy as np
from scipy import ndimage as nd

C0 = 63.5
SC = 18.0
OFFS = (-24, -12, 0, 12, 24)
PW = 24
NF = 32
PAD = (NF - PW) // 2
RSEARCH = 5

_H1 = np.hanning(PW)
_HANN = np.outer(_H1, _H1)
_HSUM = float(_HANN.sum()) + 1e-12

# design matrix for a 3x3 quadratic patch peak fit
_gx = np.array([-1.0, 0.0, 1.0])
_X3, _Y3 = np.meshgrid(_gx, _gx)
_DES3 = np.stack((np.ones(9), _X3.ravel(), _Y3.ravel(),
                  (_X3 * _X3).ravel(), (_X3 * _Y3).ravel(),
                  (_Y3 * _Y3).ravel()), axis=1)
_PINV3 = np.linalg.pinv(_DES3)


def _par1(l, c, r):
    den = l - 2.0 * c + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.7, 0.7))
    return 0.0


def _peak(S, R):
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)

    def sub(a, b, c):
        den = a - 2.0 * b + c
        if den < -1e-12:
            return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        return 0.0

    ox = sub(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < S.shape[1] - 1 else 0.0
    oy = sub(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < S.shape[0] - 1 else 0.0
    return i - R + ox, j - R + oy


def _corr_init(a, b, sw=16.0, R=10):
    n = a.shape[0]
    c = n // 2
    yy, xx = np.mgrid[:n, :n]
    w = np.exp(-((xx - c + 0.5) ** 2 + (yy - c + 0.5) ** 2) / (2.0 * sw * sw))
    ws = float(w.sum()) + 1e-12
    x = (a - float((a * w).sum()) / ws) * w
    y = (b - float((b * w).sum()) / ws) * w
    if float((x * x).sum() + (y * y).sum()) < 1e-12:
        return 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(x)) *
                                      np.fft.fft2(y)).real)
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    u1, v1 = _peak(S, R)
    u2, v2 = _peak(S[::-1, ::-1], R)
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2)


def _patch_shift(a, b):
    a = a - float(a.mean())
    b = b - float(b.mean())
    wa = a * _HANN
    wb = b * _HANN
    ea = float((wa * wa).sum()) + 1e-12
    eb = float((wb * wb).sum()) + 1e-12
    if ea < 1e-9 or eb < 1e-9:
        return 0.0, 0.0, 0.0

    PA = np.zeros((NF, NF), float)
    PB = np.zeros((NF, NF), float)
    PA[PAD:PAD + PW, PAD:PAD + PW] = wa
    PB[PAD:PAD + PW, PAD:PAD + PW] = wb
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(PA)) *
                                      np.fft.fft2(PB)).real)
    cc = NF // 2
    S = C[cc - RSEARCH:cc + RSEARCH + 1, cc - RSEARCH:cc + RSEARCH + 1]
    jj, ii = np.unravel_index(int(np.argmax(S)), S.shape)
    j = jj + cc - RSEARCH
    i = ii + cc - RSEARCH
    peak = float(C[j, i])
    quality = max(0.0, min(1.0, peak / np.sqrt(ea * eb)))
    if jj == 0 or jj == 2 * RSEARCH or ii == 0 or ii == 2 * RSEARCH:
        quality *= 0.35

    ox = oy = 0.0
    if 0 < j < NF - 1 and 0 < i < NF - 1:
        v = C[j - 1:j + 2, i - 1:i + 2].ravel()
        co = _PINV3 @ v
        uxx, uxy, uyy = 2.0 * co[3], co[4], 2.0 * co[5]
        det = uxx * uyy - uxy * uxy
        ok = (uxx < -1e-9) and (det > 1e-12)
        if ok:
            dx = -(uyy * co[1] - uxy * co[2]) / det
            dy = -(-uxy * co[1] + uxx * co[2]) / det
            if abs(dx) <= 0.85 and abs(dy) <= 0.85 and np.isfinite(dx + dy):
                ox, oy = float(dx), float(dy)
            else:
                ok = False
        if not ok:
            ox = _par1(C[j, i - 1], C[j, i], C[j, i + 1])
            oy = _par1(C[j - 1, i], C[j, i], C[j + 1, i])
    return float(i - cc) + ox, float(j - cc) + oy, quality


def _basis(offx, offy):
    X = offx / SC
    Y = offy / SC
    return np.array([1.0, X, Y, X * X, X * Y, Y * Y], float)


def _warp_pair(ca, cb, p):
    yy, xx = np.mgrid[:128, :128].astype(float)
    X = (xx - C0) / SC
    Y = (yy - C0) / SC
    U = (p[0] + p[1] * X + p[2] * Y +
         p[3] * X * X + p[4] * X * Y + p[5] * Y * Y)
    V = (p[6] + p[7] * X + p[8] * Y +
         p[9] * X * X + p[10] * X * Y + p[11] * Y * Y)
    aw = nd.map_coordinates(ca, [yy - 0.5 * V, xx - 0.5 * U],
                            order=3, mode="nearest", prefilter=False)
    bw = nd.map_coordinates(cb, [yy + 0.5 * V, xx + 0.5 * U],
                            order=3, mode="nearest", prefilter=False)
    return aw, bw


def _fit_corrections(aw, bw, rq):
    rows = []
    corr = []
    wts = []
    half = PW // 2
    for offy in OFFS:
        cy = C0 + offy
        y0 = int(cy) - (half - 1)
        for offx in OFFS:
            cx = C0 + offx
            x0 = int(cx) - (half - 1)
            pa = aw[y0:y0 + PW, x0:x0 + PW]
            pb = bw[y0:y0 + PW, x0:x0 + PW]
            if pa.shape != (PW, PW) or pb.shape != (PW, PW):
                continue
            du1, dv1, q1 = _patch_shift(pa, pb)
            du2, dv2, _ = _patch_shift(pb, pa)
            du = 0.5 * (du1 - du2)
            dv = 0.5 * (dv1 - dv2)
            prox = np.exp(-(offx * offx + offy * offy) / (2.0 * 19.0 * 19.0))
            w = prox * (0.05 + q1 * q1)
            rows.append(_basis(offx, offy))
            corr.append([du, dv])
            wts.append(w)

    if len(rows) < 8:
        return np.zeros(12, float)

    B = np.stack(rows, axis=0)
    D = np.asarray(corr, float)
    W0 = np.asarray(wts, float) + 1e-12
    if float(W0.sum()) < 1e-9:
        return np.zeros(12, float)

    # robustly discard patches with wrong peak / entering particles
    D[:, 0] = np.clip(D[:, 0], -4.0, 4.0)
    D[:, 1] = np.clip(D[:, 1], -4.0, 4.0)
    rob = np.ones(len(rows), float)
    coef = np.zeros((6, 2), float)
    ridge_shape = np.array([1e-8, 2e-4, 2e-4, rq, rq, 1.25 * rq], float)

    for it in range(3):
        ww = W0 * rob
        H = B.T @ (B * ww[:, None])
        tr = float(np.trace(H)) / 6.0 + 1e-12
        H = H + np.diag(ridge_shape * tr)
        try:
            coef = np.linalg.solve(H, B.T @ (ww[:, None] * D))
        except np.linalg.LinAlgError:
            return np.zeros(12, float)
        if not np.isfinite(coef).all():
            return np.zeros(12, float)
        res = D - B @ coef
        rn = np.sqrt((res * res).sum(axis=1))
        sc = max(1.4826 * float(np.median(rn)), 0.07)
        rob = 1.0 / (1.0 + (rn / (2.5 * sc)) ** 2)

    dp = np.zeros(12, float)
    dp[:6] = coef[:, 0]
    dp[6:] = coef[:, 1]
    return dp


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    da = A - G
    db = B - G

    # particle-band preparation, identical in both directions
    pa = nd.gaussian_filter(da, 0.75, mode="nearest") - nd.gaussian_filter(da, 3.2, mode="nearest")
    pb = nd.gaussian_filter(db, 0.75, mode="nearest") - nd.gaussian_filter(db, 3.2, mode="nearest")

    k = (128 - 96) // 2
    u0, v0 = _corr_init(pa[k:k + 96, k:k + 96], pb[k:k + 96, k:k + 96], 16.0, 10)
    p = np.zeros(12, float)
    p[0], p[6] = u0, v0

    ca = nd.spline_filter(pa, order=3, mode="nearest")
    cb = nd.spline_filter(pb, order=3, mode="nearest")

    for it in range(3):
        aw, bw = _warp_pair(ca, cb, p)
        rq = (0.10, 0.055, 0.035)[it]
        dp = _fit_corrections(aw, bw, rq)
        if not np.isfinite(dp).all():
            break
        dp[0] = np.clip(dp[0], -2.5, 2.5)
        dp[6] = np.clip(dp[6], -2.5, 2.5)
        for j in (1, 2, 7, 8):
            dp[j] = np.clip(dp[j], -1.2, 1.2)
        for j in (3, 4, 5, 9, 10, 11):
            dp[j] = np.clip(dp[j], -0.6, 0.6)
        p = p + dp
        p[0] = np.clip(p[0], -12.0, 12.0)
        p[6] = np.clip(p[6], -12.0, 12.0)
        for j in (1, 2, 7, 8):
            p[j] = np.clip(p[j], -7.0, 7.0)
        for j in (3, 4, 5, 9, 10, 11):
            p[j] = np.clip(p[j], -2.5, 2.5)

    av = 8.25 / (SC * SC)
    u = float(p[0] + (p[3] + p[5]) * av)
    v = float(p[6] + (p[9] + p[11]) * av)
    if not (np.isfinite(u) and np.isfinite(v)) or np.hypot(u, v) > 16.0:
        return float(u0), float(v0)
    return u, v
