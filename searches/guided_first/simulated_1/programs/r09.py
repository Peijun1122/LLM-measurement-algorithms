import numpy as np
from scipy import ndimage as nd

N = 64
OFF = 32
CC = 31.5
CEN = 63.5
L = 8.0

_YY, _XX = np.mgrid[:N, :N].astype(float)
_XR = _XX - CC
_YR = _YY - CC
_R2 = _XR * _XR + _YR * _YR


def _sub3(C, ky, kx):
    vals = []
    for a in (C[ky, kx - 1:kx + 2], C[ky - 1:ky + 2, kx]):
        mn = float(a.min())
        sc = float(a.max()) - mn
        if sc <= 1e-12:
            vals.append(0.0)
            continue
        eps = 1e-6 * sc + 1e-12
        l = np.log(np.maximum(a - mn, 0.0) + eps)
        den = float(l[0] - 2.0 * l[1] + l[2])
        if den >= -1e-12:
            vals.append(0.0)
        else:
            vals.append(float(np.clip(0.5 * (l[0] - l[2]) / den, -0.65, 0.65)))
    return vals[0], vals[1]


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    d = d - nd.gaussian_filter(d, 4.0, mode='nearest')
    return d


def _fallback(PA, PB):
    w = np.exp(-_R2 / (2.0 * 15.0 ** 2))
    a = PA * w
    b = PB - np.median(PB)
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 9
    c = N // 2
    Z = C[c - R:c + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    ky, kx = c - R + int(j), c - R + int(i)
    fx, fy = _sub3(C, ky, kx)
    return float(np.clip(kx - c + fx, -9.0, 9.0)), float(
        np.clip(ky - c + fy, -9.0, 9.0)
    )


def _initial_peaks(a, b):
    w = np.exp(-_R2 / (2.0 * 16.0 ** 2))
    aa = a * w
    bb = b - np.median(b)
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    mx = nd.maximum_filter(C, size=3, mode='nearest')
    c = N // 2
    R = 9
    raw = []
    for y in range(c - R, c + R + 1):
        for x in range(c - R, c + R + 1):
            if (x - c) ** 2 + (y - c) ** 2 > 9.2 ** 2:
                continue
            if C[y, x] == mx[y, x] and C[y, x] > 0.0:
                fx, fy = _sub3(C, y, x)
                u = x - c + fx
                v = y - c + fy
                raw.append((float(C[y, x]), u, v))
    raw.sort(key=lambda z: -z[0])
    peaks = []
    for _, u, v in raw:
        if all((u - p[0]) ** 2 + (v - p[1]) ** 2 > 2.0 ** 2 for p in peaks):
            peaks.append((u, v))
        if len(peaks) >= 4:
            break
    if all(p[0] ** 2 + p[1] ** 2 > 2.0 ** 2 for p in peaks):
        peaks.append((0.0, 0.0))
    if not peaks:
        j, i = np.unravel_index(np.argmax(C[c - R:c + R + 1, c - R:c + R + 1]), (2 * R + 1, 2 * R + 1))
        peaks = [(float(i - R), float(j - R))]
    return peaks[:4]


def _fit_level(a, b, bx, by, order, s_sp, cu, cv, iters):
    if order == 0:
        k = 1
    elif order == 1:
        k = 3
    else:
        k = 6
    if len(cu) != k:
        cu = np.zeros(k, float)
        cv = np.zeros(k, float)

    base = np.exp(-_R2 / (2.0 * s_sp * s_sp))
    mask = _R2 < (2.7 * s_sp) ** 2
    if int(mask.sum()) < 20:
        return cu, cv, -1.0

    xr = _XR[mask]
    yr = _YR[mask]
    zx = xr / L
    zy = yr / L
    if order == 0:
        Bm = np.ones((len(xr), 1), float)
    elif order == 1:
        Bm = np.column_stack((np.ones(len(xr)), zx, zy))
    else:
        Bm = np.column_stack(
            (np.ones(len(xr)), zx, zy, zx * zx, zx * zy, zy * zy)
        )

    av = a[mask]
    med = float(np.median(a))
    sig = 1.4826 * float(np.median(np.abs(a - med))) + 1e-9
    imgw = 0.12 + 0.88 * np.clip((av - med) / (3.0 * sig), 0.0, 1.0)
    w_static = base[mask] * imgw

    for _ in range(iters):
        U = Bm @ cu
        V = Bm @ cv
        xx = xr + U
        yy = yr + V
        ins = (xx >= 0.5) & (xx <= N - 1.5) & (yy >= 0.5) & (yy <= N - 1.5)
        w0 = w_static * ins
        sw0 = float(w0.sum())
        if sw0 <= 1e-12:
            return cu, cv, -1.0

        bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        gx = nd.map_coordinates(bx, [yy, xx], order=3, mode='nearest')
        gy = nd.map_coordinates(by, [yy, xx], order=3, mode='nearest')
        r = bw - av
        sc = np.sqrt(float((w0 * r * r).sum()) / sw0) + 1e-9
        rho = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2)
        w = w0 * rho

        J = np.concatenate(
            (gx[:, None] * Bm, gy[:, None] * Bm), axis=1
        )
        H = J.T @ (J * w[:, None])
        rhs = J.T @ (w * r)
        tr = float(np.trace(H))
        if not np.isfinite(tr) or tr <= 1e-14:
            break
        dim = H.shape[0]
        H[np.diag_indices(dim)] += 2e-4 * tr / dim + 1e-12
        if order == 2:
            qi = [3, 4, 5, k + 3, k + 4, k + 5]
            H[qi, qi] += 2e-3 * tr / dim

        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break
        dp[0] = np.clip(dp[0], -1.0, 1.0)
        dp[k] = np.clip(dp[k], -1.0, 1.0)
        if k > 1:
            other = np.ones(2 * k, bool)
            other[0] = False
            other[k] = False
            dp[other] = np.clip(dp[other], -1.2, 1.2)
        cu = cu + dp[:k]
        cv = cv + dp[k:]
        cu[0] = np.clip(cu[0], -9.5, 9.5)
        cv[0] = np.clip(cv[0], -9.5, 9.5)
        if k > 1:
            cu[1:] = np.clip(cu[1:], -25.0, 25.0)
            cv[1:] = np.clip(cv[1:], -25.0, 25.0)
        if float(np.max(np.abs(dp))) < 0.001:
            break

    U = Bm @ cu
    V = Bm @ cv
    xx = xr + U
    yy = yr + V
    ins = (xx >= 0.5) & (xx <= N - 1.5) & (yy >= 0.5) & (yy <= N - 1.5)
    bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
    ww = w_static * ins
    sw = float(ww.sum())
    if sw <= 1e-12:
        return cu, cv, -1.0
    am = float((ww * av).sum() / sw)
    bm = float((ww * bw).sum() / sw)
    da = av - am
    db = bw - bm
    va = float((ww * da * da).sum())
    vb = float((ww * db * db).sum())
    if va <= 1e-14 or vb <= 1e-14:
        return cu, cv, -1.0
    corr = float((ww * da * db).sum() / np.sqrt(va * vb))
    return cu, cv, corr


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    Ac = A[OFF:OFF + N, OFF:OFF + N]
    Bc = B[OFF:OFF + N, OFF:OFF + N]
    Gc = G[OFF:OFF + N, OFF:OFF + N]

    PA = _prep(Ac, Gc)
    PB = _prep(Bc, Gc)
    if not (np.all(np.isfinite(PA)) and np.all(np.isfinite(PB))):
        return 0.0, 0.0

    med = float(np.median(PA))
    mad = 1.4826 * float(np.median(np.abs(PA - med))) + 1e-9
    snr = (float(np.percentile(PA, 99.5)) - med) / mad
    last_sm = 0.35 if snr < 5.5 else 0.15
    sigs = (1.8, 1.0, 0.55, last_sm)

    cache = {}
    for sg in sigs:
        aa = nd.gaussian_filter(PA, sg, mode='nearest')
        bb = nd.gaussian_filter(PB, sg, mode='nearest')
        by, bx = np.gradient(bb)
        cache[sg] = (aa, bb, bx, by)

    a10, b10, _, _ = cache[1.0]
    peaks = _initial_peaks(a10, b10)

    a18, b18, bx18, by18 = cache[1.8]
    best = None
    for u0, v0 in peaks:
        cu = np.array([np.clip(u0, -9.0, 9.0)], float)
        cv = np.array([np.clip(v0, -9.0, 9.0)], float)
        cu, cv, corr = _fit_level(
            a18, b18, bx18, by18, 0, 7.2, cu, cv, 5
        )
        if best is None or corr > best[0]:
            best = (corr, cu, cv)

    if best is None:
        return _fallback(PA, PB)

    cu, cv = best[1], best[2]
    cu = np.array([cu[0], 0.0, 0.0], float)
    cv = np.array([cv[0], 0.0, 0.0], float)

    a10, b10, bx10, by10 = cache[1.0]
    cu, cv, c1 = _fit_level(a10, b10, bx10, by10, 1, 7.2, cu, cv, 5)

    a55, b55, bx55, by55 = cache[0.55]
    cu, cv, c2 = _fit_level(a55, b55, bx55, by55, 1, 7.2, cu, cv, 4)

    cu = np.concatenate((cu, np.zeros(3, float)))
    cv = np.concatenate((cv, np.zeros(3, float)))

    af, bf, bxf, byf = cache[last_sm]
    cu, cv, c3 = _fit_level(af, bf, bxf, byf, 2, 8.0, cu, cv, 4)
    cu, cv, c4 = _fit_level(af, bf, bxf, byf, 2, 8.0, cu, cv, 4)

    if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))) or c4 < -0.02:
        return _fallback(PA, PB)

    fac = 8.25 / (L * L)
    du_curv = (cu[3] + cu[5]) * fac
    dv_curv = (cv[3] + cv[5]) * fac
    du_curv = float(np.clip(du_curv, -0.22, 0.22))
    dv_curv = float(np.clip(dv_curv, -0.22, 0.22))

    u = float(cu[0] + du_curv)
    v = float(cv[0] + dv_curv)
    if not (np.isfinite(u) and np.isfinite(v)):
        return _fallback(PA, PB)
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
