import numpy as np
from scipy import ndimage as nd

_M = 9
_H = 127.0 / (_M - 1)
_K = _M * _M


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial(A, B):
    q = 64
    k = (A.shape[0] - q) // 2
    a0 = A[k:k + q, k:k + q]
    b0 = B[k:k + q, k:k + q]
    yy, xx = np.mgrid[:q, :q]
    c = (q - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 9.0 ** 2))
    a = (a0 - (a0 * w).sum() / (w.sum() + 1e-12)) * w
    b = b0 - b0.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 10
    cc = q // 2
    S = corr[cc - R:cc + R + 1, cc - R:cc + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = int(np.clip(i, 1, 2 * R - 1))
    j = int(np.clip(j, 1, 2 * R - 1))
    du = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
    dv = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
    return float(du), float(dv)


_Y, _X = np.mgrid[:128, :128].astype(float)
_Yf = _Y.ravel()
_Xf = _X.ravel()
_NY = _Y / _H
_NX = _X / _H
_R2 = (_X - 63.5) ** 2 + (_Y - 63.5) ** 2
_W0 = np.exp(-_R2 / (2.0 * 30.0 ** 2))

_xidx = np.minimum((_Xf / _H).astype(int), _M - 2)
_yidx = np.minimum((_Yf / _H).astype(int), _M - 2)

_CELLS = []
for jy in range(_M - 1):
    for ix in range(_M - 1):
        mask = (_xidx == ix) & (_yidx == jy)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        tx = np.clip((_Xf[idx] - ix * _H) / _H, 0.0, 1.0)
        ty = np.clip((_Yf[idx] - jy * _H) / _H, 0.0, 1.0)
        ph = np.stack([
            (1.0 - tx) * (1.0 - ty),
            tx * (1.0 - ty),
            (1.0 - tx) * ty,
            tx * ty,
        ], axis=1)
        n00 = jy * _M + ix
        n10 = jy * _M + ix + 1
        n01 = (jy + 1) * _M + ix
        n11 = (jy + 1) * _M + ix + 1
        _CELLS.append((idx, np.ascontiguousarray(ph),
                       np.array([n00, n10, n01, n11], dtype=int)))

_L = np.zeros((_K, _K), float)


def _add_penalty(inds, coeff, wt):
    for a, ia in enumerate(inds):
        for b, ib in enumerate(inds):
            _L[ia, ib] += wt * coeff[a] * coeff[b]


for j in range(_M):
    for i in range(1, _M - 1):
        _add_penalty([j * _M + i - 1, j * _M + i, j * _M + i + 1],
                     [1.0, -2.0, 1.0], 1.0)
for i in range(_M):
    for j in range(1, _M - 1):
        _add_penalty([(j - 1) * _M + i, j * _M + i, (j + 1) * _M + i],
                     [1.0, -2.0, 1.0], 1.0)
for j in range(_M - 1):
    for i in range(_M - 1):
        _add_penalty([
            j * _M + i, j * _M + i + 1,
            (j + 1) * _M + i, (j + 1) * _M + i + 1
        ], [1.0, -1.0, -1.0, 1.0], 0.5)
for j in range(_M):
    for i in range(_M - 1):
        _add_penalty([j * _M + i, j * _M + i + 1], [1.0, -1.0], 0.01)
for j in range(_M - 1):
    for i in range(_M):
        _add_penalty([j * _M + i, (j + 1) * _M + i], [1.0, -1.0], 0.01)

_TRACE_L = float(np.trace(_L)) + 1e-12

_CYY, _CXX = np.mgrid[59:69, 59:69].astype(float)


def estimate(A, B, G):
    A = np.asarray(A, float) - np.asarray(G, float)
    B = np.asarray(B, float) - np.asarray(G, float)
    A -= np.median(A)
    B -= np.median(B)

    u0, v0 = _initial(A, B)
    Un = np.full(_K, u0, float)
    Vn = np.full(_K, v0, float)

    stages = (
        (1.6, 5, 0.015),
        (0.85, 4, 0.004),
        (0.0, 4, 0.0015),
    )

    for sigma, iters, regfrac in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(A, sigma, mode='nearest')
            b = nd.gaussian_filter(B, sigma, mode='nearest')
        else:
            a = A
            b = B
        ay, ax = np.gradient(a)
        bs = nd.spline_filter(b, order=3, mode='nearest')

        for _ in range(iters):
            U = nd.map_coordinates(
                Un.reshape(_M, _M), [_NY, _NX],
                order=1, mode='nearest', prefilter=False)
            V = nd.map_coordinates(
                Vn.reshape(_M, _M), [_NY, _NX],
                order=1, mode='nearest', prefilter=False)

            yy = _Y + V
            xx = _X + U
            bw = nd.map_coordinates(
                bs, [yy, xx], order=3, mode='nearest', prefilter=False)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            inside = ((yy >= 0.0) & (yy <= 127.0) &
                      (xx >= 0.0) & (xx <= 127.0))
            wi = _W0 * inside
            den = float(wi.sum()) + 1e-12
            sc = float(np.sqrt((wi * r * r).sum() / den)) + 1e-9
            w = wi / (1.0 + (r / (2.0 * sc)) ** 2)

            gxf = gx.ravel()
            gyf = gy.ravel()
            rf = r.ravel()
            wf = w.ravel()

            Huu = np.zeros((_K, _K), float)
            Huv = np.zeros((_K, _K), float)
            Hvv = np.zeros((_K, _K), float)
            ru = np.zeros(_K, float)
            rv = np.zeros(_K, float)

            for idx, ph, n4 in _CELLS:
                gxv = gxf[idx]
                gyv = gyf[idx]
                rv0 = rf[idx]
                wv = wf[idx]
                Huu[np.ix_(n4, n4)] += ph.T @ (
                    ph * (wv * gxv * gxv)[:, None])
                Huv[np.ix_(n4, n4)] += ph.T @ (
                    ph * (wv * gxv * gyv)[:, None])
                Hvv[np.ix_(n4, n4)] += ph.T @ (
                    ph * (wv * gyv * gyv)[:, None])
                ru[n4] += ph.T @ (wv * gxv * rv0)
                rv[n4] += ph.T @ (wv * gyv * rv0)

            trdata = float(np.trace(Huu) + np.trace(Hvv))
            if trdata < 1e-12:
                break
            lam = regfrac * trdata / _TRACE_L
            Huu += lam * _L
            Hvv += lam * _L
            tiny = 1e-7 * trdata / _K + 1e-12
            Huu.flat[::_K + 1] += tiny
            Hvv.flat[::_K + 1] += tiny

            Hm = np.empty((2 * _K, 2 * _K), float)
            Hm[:_K, :_K] = Huu
            Hm[:_K, _K:] = Huv
            Hm[_K:, :_K] = Huv.T
            Hm[_K:, _K:] = Hvv
            rhs = np.concatenate([ru, rv])

            try:
                dp = -np.linalg.solve(Hm, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(Hm, rhs, rcond=None)[0]
            dp = np.clip(dp, -0.75, 0.75)
            Un += dp[:_K]
            Vn += dp[_K:]
            Un = np.clip(Un, -12.0, 12.0)
            Vn = np.clip(Vn, -12.0, 12.0)
            if max(np.max(np.abs(dp[:_K])), np.max(np.abs(dp[_K:]))) < 2e-3:
                break

    Uc = nd.map_coordinates(
        Un.reshape(_M, _M), [_CYY / _H, _CXX / _H],
        order=1, mode='nearest', prefilter=False)
    Vc = nd.map_coordinates(
        Vn.reshape(_M, _M), [_CYY / _H, _CXX / _H],
        order=1, mode='nearest', prefilter=False)
    return float(np.mean(Uc)), float(np.mean(Vc))
