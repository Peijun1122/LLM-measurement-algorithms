import numpy as np
from scipy import ndimage as nd

_CROP = 48
_K = (128 - _CROP) // 2
_CENTER = 63.5
_SPACING = 12.0

def _make_basis(Y, X):
    vy = np.asarray(Y, float).ravel()
    vx = np.asarray(X, float).ravel()
    gy = (vy - _CENTER) / _SPACING + 2.0
    gx = (vx - _CENTER) / _SPACING + 2.0
    iy = np.clip(np.floor(gy).astype(int), 0, 3)
    ix = np.clip(np.floor(gx).astype(int), 0, 3)
    sy = np.clip(gy - iy, 0.0, 1.0)
    sx = np.clip(gx - ix, 0.0, 1.0)
    rows = np.arange(vy.size)
    Bm = np.zeros((vy.size, 25), float)
    Bm[rows, iy * 5 + ix] += (1.0 - sy) * (1.0 - sx)
    Bm[rows, iy * 5 + ix + 1] += (1.0 - sy) * sx
    Bm[rows, (iy + 1) * 5 + ix] += sy * (1.0 - sx)
    Bm[rows, (iy + 1) * 5 + ix + 1] += sy * sx
    return Bm

_Y, _X = np.mgrid[_K:_K + _CROP, _K:_K + _CROP].astype(float)
_YF, _XF = _Y.ravel(), _X.ravel()
_BASIS = _make_basis(_Y, _X)

_CY, _CX = np.mgrid[59:69, 59:69].astype(float)
_CBASIS = _make_basis(_CY, _CX).mean(axis=0)

_DX = (_X - _CENTER).ravel()
_DY = (_Y - _CENTER).ravel()
_R2 = _DX * _DX + _DY * _DY
_W0 = np.exp(-_R2 / (2.0 * 13.0 * 13.0))
_W0_SUM = float(_W0.sum())
_NP = _Y.size

_R1 = np.zeros((25, 25), float)
_R2M = np.zeros((25, 25), float)

def _add_row(R, idx, coef):
    idx = np.asarray(idx, int)
    coef = np.asarray(coef, float)
    R[np.ix_(idx, idx)] += np.outer(coef, coef)

for j in range(5):
    for i in range(1, 4):
        _add_row(_R2M, [j * 5 + i - 1, j * 5 + i, j * 5 + i + 1], [1.0, -2.0, 1.0])
    for i in range(4):
        _add_row(_R1, [j * 5 + i, j * 5 + i + 1], [-1.0, 1.0])

for i in range(5):
    for j in range(1, 4):
        _add_row(_R2M, [(j - 1) * 5 + i, j * 5 + i, (j + 1) * 5 + i], [1.0, -2.0, 1.0])
    for j in range(4):
        _add_row(_R1, [j * 5 + i, (j + 1) * 5 + i], [-1.0, 1.0])

for j in range(4):
    for i in range(4):
        _add_row(
            _R2M,
            [j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i, (j + 1) * 5 + i + 1],
            [1.0, -1.0, -1.0, 1.0],
        )

def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    P = P - nd.gaussian_filter(P, 6.0, mode="nearest")
    return P

def _parabola(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))

def _peak_search(S, R):
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    if iy <= 0 or ix <= 0 or iy >= 2 * R or ix >= 2 * R:
        return 0.0, 0.0, 0.0
    peak = float(S[iy, ix])
    sd = float(S.std())
    if peak <= 0.0 or sd <= 1e-12:
        return 0.0, 0.0, 0.0
    q = (peak - float(S.mean())) / sd
    ox = _parabola(S[iy, ix - 1], peak, S[iy, ix + 1])
    oy = _parabola(S[iy - 1, ix], peak, S[iy + 1, ix])
    return float(ix - R + ox), float(iy - R + oy), float(q)

_PW = 36
_PCO = np.arange(_PW, dtype=float) - (_PW - 1) / 2.0
_PWW = np.outer(
    np.exp(-(_PCO * _PCO) / (2.0 * 9.5 * 9.5)),
    np.exp(-(_PCO * _PCO) / (2.0 * 9.5 * 9.5)),
)
_PWW_SUM = float(_PWW.sum())
_SQRT_W = np.sqrt(_PWW)

def _block_corr(PA, PB, sy0, sx0, R=10):
    a = PA[sy0:sy0 + _PW, sx0:sx0 + _PW]
    b = PB[sy0:sy0 + _PW, sx0:sx0 + _PW]
    a = (a - float((a * _PWW).sum()) / _PWW_SUM) * _SQRT_W
    b = (b - float((b * _PWW).sum()) / _PWW_SUM) * _SQRT_W

    N = 64
    o = (N - _PW) // 2
    ap = np.zeros((N, N), float)
    bp = np.zeros((N, N), float)
    ap[o:o + _PW, o:o + _PW] = a
    bp[o:o + _PW, o:o + _PW] = b

    C = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(ap)) * np.fft.rfft2(bp), s=(N, N))
    )
    mid = N // 2
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    u1, v1, q1 = _peak_search(S, R)
    u2, v2, q2 = _peak_search(S[::-1, ::-1], R)
    if q1 < 1.2 or q2 < 1.2:
        return 0.0, 0.0, 0.0
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2), 0.5 * (q1 + q2)

def _initial_grid(PA, PB):
    U = np.zeros((5, 5), float)
    V = np.zeros((5, 5), float)
    Q = np.zeros((5, 5), float)
    for j in range(5):
        sy0 = 22 + 12 * j
        for i in range(5):
            sx0 = 22 + 12 * i
            u, v, q = _block_corr(PA, PB, sy0, sx0)
            U[j, i] = u
            V[j, i] = v
            Q[j, i] = q

    valid = (Q > 1.7) & (np.abs(U) < 10.5) & (np.abs(V) < 10.5)
    if not np.any(valid):
        return np.zeros(25, float), np.zeros(25, float)

    if np.any(~valid):
        gy, gx = np.mgrid[:5, :5].astype(float)
        for j in range(5):
            for i in range(5):
                if valid[j, i]:
                    continue
                ww = np.exp(-((gy - j) ** 2 + (gx - i) ** 2) / (2.0 * 1.4 * 1.4))
                ww *= valid * np.maximum(Q, 0.1)
                sw = float(ww.sum())
                if sw > 1e-9:
                    U[j, i] = float((ww * U).sum()) / sw
                    V[j, i] = float((ww * V).sum()) / sw
                else:
                    U[j, i] = float(np.median(U[valid]))
                    V[j, i] = float(np.median(V[valid]))

    return np.clip(U.ravel(), -9.5, 9.5), np.clip(V.ravel(), -9.5, 9.5)

def _weighted_median_abs(r, q):
    ar = np.abs(r)
    idx = np.argsort(ar)
    a = ar[idx]
    qs = q[idx]
    cw = np.cumsum(qs)
    tot = float(cw[-1]) if cw.size else 0.0
    if not np.isfinite(tot) or tot <= 1e-14:
        return 0.0
    k = int(np.searchsorted(cw, 0.5 * tot))
    k = min(max(k, 0), a.size - 1)
    return float(a[k])

def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    qsl = slice(24, 104)
    sc = np.sqrt(0.5 * (float(np.mean(PA[qsl, qsl] ** 2)) +
                        float(np.mean(PB[qsl, qsl] ** 2))))
    if not np.isfinite(sc) or sc < 1e-10:
        return 0.0, 0.0
    PA /= sc
    PB /= sc

    pu, pv = _initial_grid(PA, PB)
    p = np.concatenate([pu, pv]).astype(float)

    stages = (
        (1.40, 4, 0.062, 2.50, 1.0, False),
        (0.70, 4, 0.028, 2.20, 1.0, False),
        (0.00, 5, 0.014, 2.15, 0.8, True),
    )

    for sig, iters, lam2, csig, clipv, robust_scale in stages:
        if sig > 0.0:
            As = nd.gaussian_filter(PA, sig, mode="nearest")
            Bs = nd.gaussian_filter(PB, sig, mode="nearest")
        else:
            As = PA
            Bs = PB

        gyA, gxA = np.gradient(As)
        gyB, gxB = np.gradient(Bs)
        Asf = nd.spline_filter(As, order=3, mode="nearest")
        Bsf = nd.spline_filter(Bs, order=3, mode="nearest")

        for _ in range(iters):
            U = _BASIS @ p[:25]
            V = _BASIS @ p[25:]

            ya = _YF - 0.5 * V
            xa = _XF - 0.5 * U
            yb = _YF + 0.5 * V
            xb = _XF + 0.5 * U

            av = nd.map_coordinates(Asf, [ya, xa], order=3, mode="nearest", prefilter=False)
            bv = nd.map_coordinates(Bsf, [yb, xb], order=3, mode="nearest", prefilter=False)

            gxa = nd.map_coordinates(gxA, [ya, xa], order=1, mode="nearest")
            gya = nd.map_coordinates(gyA, [ya, xa], order=1, mode="nearest")
            gxb = nd.map_coordinates(gxB, [yb, xb], order=1, mode="nearest")
            gyb = nd.map_coordinates(gyB, [yb, xb], order=1, mode="nearest")

            gx = 0.5 * (gxa + gxb)
            gy = 0.5 * (gya + gyb)
            r = bv - av

            rms = np.sqrt(float((_W0 * r * r).sum()) / (_W0_SUM + 1e-12)) + 1e-9
            if robust_scale:
                gq = _W0 * (gx * gx + gy * gy)
                smed = _weighted_median_abs(r, gq)
                scale = max(smed, 0.05 * rms, 1e-6)
                wr = 1.0 / (1.0 + (r / (csig * scale)) ** 2)
            else:
                wr = 1.0 / (1.0 + (r / (csig * rms)) ** 2)

            w = _W0 * wr
            sw = float(w.sum())
            if not np.isfinite(sw) or sw < 1e-12:
                break
            w /= sw

            Bm = _BASIS
            Huu = Bm.T @ (Bm * (w * gx * gx)[:, None])
            Huv = Bm.T @ (Bm * (w * gx * gy)[:, None])
            Hvv = Bm.T @ (Bm * (w * gy * gy)[:, None])
            ru = Bm.T @ (w * gx * r)
            rv = Bm.T @ (w * gy * r)

            H50 = np.empty((50, 50), float)
            base = (float(np.trace(Huu)) + float(np.trace(Hvv))) / 50.0
            if not np.isfinite(base) or base < 1e-14:
                break

            regmat = base * (0.002 * _R1 + lam2 * _R2M)
            regmat[np.diag_indices(25)] += base * 1e-5

            H50[:25, :25] = Huu + regmat
            H50[:25, 25:] = Huv
            H50[25:, :25] = Huv.T
            H50[25:, 25:] = Hvv + regmat

            rhs = np.concatenate([
                ru + regmat @ p[:25],
                rv + regmat @ p[25:],
            ])

            try:
                dp = -np.linalg.solve(H50, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            dp = np.clip(dp, -clipv, clipv)
            p += dp
            p[:25] = np.clip(p[:25], -11.0, 11.0)
            p[25:] = np.clip(p[25:], -11.0, 11.0)

            if float(np.abs(dp).sum()) < 2e-3:
                break

    u_out = float(_CBASIS @ p[:25])
    v_out = float(_CBASIS @ p[25:])
    if not (np.isfinite(u_out) and np.isfinite(v_out)):
        return 0.0, 0.0
    return float(np.clip(u_out, -11.0, 11.0)), float(np.clip(v_out, -11.0, 11.0))
