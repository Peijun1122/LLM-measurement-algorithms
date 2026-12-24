import numpy as np
from scipy import ndimage as nd

# Geometry
_CENTER = 63.5
_GRID = 7
_NN = _GRID * _GRID
_SPACING = 8.0
_NODE0 = _CENTER - 3.0 * _SPACING
_COORDS = np.arange(40, 88, dtype=float)

_Y, _X = np.mgrid[40:88, 40:88].astype(float)
_YF = _Y.ravel()
_XF = _X.ravel()
_NP = _YF.size

def _make_sparse(Y, X):
    vy = np.asarray(Y, float).ravel()
    vx = np.asarray(X, float).ravel()
    gy = np.clip((vy - _NODE0) / _SPACING, 0.0, _GRID - 1.0 - 1e-9)
    gx = np.clip((vx - _NODE0) / _SPACING, 0.0, _GRID - 1.0 - 1e-9)
    iy = np.floor(gy).astype(np.int32)
    ix = np.floor(gx).astype(np.int32)
    sy = gy - iy
    sx = gx - ix
    nidx = np.stack([
        iy * _GRID + ix,
        iy * _GRID + ix + 1,
        (iy + 1) * _GRID + ix,
        (iy + 1) * _GRID + ix + 1,
    ], axis=1).astype(np.int32)
    bw = np.stack([
        (1.0 - sy) * (1.0 - sx),
        (1.0 - sy) * sx,
        sy * (1.0 - sx),
        sy * sx,
    ], axis=1)
    return nidx, bw

_NIDX, _BW = _make_sparse(_Y, _X)
_NIDX_FLAT = _NIDX.ravel().astype(np.int64)
_BW_FLAT = _BW.ravel()
_PAIR_IDX = (_NIDX[:, :, None] * _NN + _NIDX[:, None, :]).reshape(-1).astype(np.int64)
_WPROD_FLAT = (_BW[:, :, None] * _BW[:, None, :]).reshape(-1)

# Central 10 x 10 evaluation basis
_CY, _CX = np.mgrid[59:69, 59:69].astype(float)
_CN, _CB = _make_sparse(_CY, _CX)
_CBASIS = np.bincount(
    _CN.ravel(), weights=_CB.ravel(), minlength=_NN
).astype(float) / 100.0

_DX = (_X - _CENTER).ravel()
_DY = (_Y - _CENTER).ravel()
_R2 = _DX * _DX + _DY * _DY
_W0 = np.exp(-_R2 / (2.0 * 12.0 * 12.0))
_W0_SUM = float(_W0.sum())

# Regularizers on the 7 x 7 net
def _make_rows():
    r1_rows = []
    r2_rows = []
    def add(lst, idx, coef):
        v = np.zeros(_NN, float)
        for k, c in zip(idx, coef):
            v[k] += c
        lst.append(v)

    for j in range(_GRID):
        for i in range(1, _GRID - 1):
            add(r2_rows, [j * _GRID + i - 1, j * _GRID + i, j * _GRID + i + 1],
                [1.0, -2.0, 1.0])
        for i in range(_GRID - 1):
            add(r1_rows, [j * _GRID + i, j * _GRID + i + 1], [-1.0, 1.0])

    for i in range(_GRID):
        for j in range(1, _GRID - 1):
            add(r2_rows, [(j - 1) * _GRID + i, j * _GRID + i, (j + 1) * _GRID + i],
                [1.0, -2.0, 1.0])
        for j in range(_GRID - 1):
            add(r1_rows, [j * _GRID + i, (j + 1) * _GRID + i], [-1.0, 1.0])

    for j in range(_GRID - 1):
        for i in range(_GRID - 1):
            add(r2_rows,
                [j * _GRID + i, j * _GRID + i + 1,
                 (j + 1) * _GRID + i, (j + 1) * _GRID + i + 1],
                [1.0, -1.0, -1.0, 1.0])

    return np.asarray(r1_rows), np.asarray(r2_rows)

_R1C, _R2C = _make_rows()
_R1 = _R1C.T @ _R1C
_R2 = _R2C.T @ _R2C

def _node_matrix(coef):
    vals = _WPROD_FLAT * np.repeat(coef, 16)
    return np.bincount(
        _PAIR_IDX, weights=vals, minlength=_NN * _NN
    ).reshape(_NN, _NN).astype(float)

def _node_vector(coef):
    return np.bincount(
        _NIDX_FLAT,
        weights=_BW_FLAT * np.repeat(coef, 4),
        minlength=_NN,
    ).astype(float)

# Preprocessing
def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    P = P - nd.gaussian_filter(P, 6.0, mode='nearest')
    return P

# Coarse exchange-symmetric block correlation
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
_PWW = np.outer(
    np.exp(-((np.arange(_PW) - (_PW - 1) / 2.0) ** 2) / (2.0 * 9.5 * 9.5)),
    np.exp(-((np.arange(_PW) - (_PW - 1) / 2.0) ** 2) / (2.0 * 9.5 * 9.5)),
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
    m = N // 2
    S = C[m - R:m + R + 1, m - R:m + R + 1]
    u1, v1, q1 = _peak_search(S, R)
    u2, v2, q2 = _peak_search(S[::-1, ::-1], R)
    if q1 < 1.2 or q2 < 1.2:
        return 0.0, 0.0, 0.0
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2), 0.5 * (q1 + q2)

def _global_corr(PA, PB):
    a0 = PA[20:108, 20:108]
    b0 = PB[20:108, 20:108]
    sz = a0.shape[0]
    yy, xx = np.mgrid[:sz, :sz].astype(float)
    c = (sz - 1) / 2.0
    w = np.exp(-(((xx - c) ** 2 + (yy - c) ** 2)) / (2.0 * 27.0 * 27.0))
    sw = np.sqrt(w)
    a = (a0 - float((a0 * w).sum()) / (float(w.sum()) + 1e-12)) * sw
    b = (b0 - float((b0 * w).sum()) / (float(w.sum()) + 1e-12)) * sw

    N = 128
    o = (N - sz) // 2
    ap = np.zeros((N, N), float)
    bp = np.zeros((N, N), float)
    ap[o:o + sz, o:o + sz] = a
    bp[o:o + sz, o:o + sz] = b
    C = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(ap)) * np.fft.rfft2(bp), s=(N, N))
    )
    R = 10
    m = N // 2
    S = C[m - R:m + R + 1, m - R:m + R + 1]
    u1, v1, q1 = _peak_search(S, R)
    u2, v2, q2 = _peak_search(S[::-1, ::-1], R)
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2), 0.5 * (q1 + q2)

_CLY, _CLX = np.meshgrid(
    np.arange(_GRID, dtype=float) * (2.0 / 3.0),
    np.arange(_GRID, dtype=float) * (2.0 / 3.0),
    indexing='ij',
)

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
    nval = int(valid.sum())
    if nval == 0:
        gu, gv, gq = _global_corr(PA, PB)
        if not (np.isfinite(gu) and np.isfinite(gv) and gq > 0.4):
            gu, gv = 0.0, 0.0
        U[:] = np.clip(gu, -9.5, 9.5)
        V[:] = np.clip(gv, -9.5, 9.5)
    else:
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
        U = np.clip(U, -9.5, 9.5)
        V = np.clip(V, -9.5, 9.5)

    Uf = nd.map_coordinates(U, [_CLY, _CLX], order=1, mode='nearest')
    Vf = nd.map_coordinates(V, [_CLY, _CLX], order=1, mode='nearest')
    return np.clip(Uf.ravel(), -9.5, 9.5), np.clip(Vf.ravel(), -9.5, 9.5)

def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    qsl = slice(24, 104)
    sc = np.sqrt(
        0.5 * (float(np.mean(PA[qsl, qsl] ** 2)) +
               float(np.mean(PB[qsl, qsl] ** 2)))
    )
    if not np.isfinite(sc) or sc < 1e-10:
        return 0.0, 0.0
    PA /= sc
    PB /= sc

    pu, pv = _initial_grid(PA, PB)
    p = np.concatenate([pu, pv]).astype(float)

    # (smoothing sigma, iterations, curvature regularization, robust residual scale, step clip, adaptive)
    stages = (
        (1.40, 4, 0.135, 2.50, 1.0, False),
        (0.70, 4, 0.063, 2.20, 1.0, False),
        (0.00, 5, 0.032, 2.00, 0.8, True),
    )

    for sig, iters, lam2, csig, clipv, adaptive in stages:
        if sig > 0.0:
            As = nd.gaussian_filter(PA, sig, mode='nearest')
            Bs = nd.gaussian_filter(PB, sig, mode='nearest')
        else:
            As = PA
            Bs = PB

        gyA, gxA = np.gradient(As)
        gyB, gxB = np.gradient(Bs)
        Asf = nd.spline_filter(As, order=3, mode='nearest')
        Bsf = nd.spline_filter(Bs, order=3, mode='nearest')

        for _ in range(iters):
            U = _node_vector(p[: _NN])
            V = _node_vector(p[_NN:])

            ya = _YF - 0.5 * V
            xa = _XF - 0.5 * U
            yb = _YF + 0.5 * V
            xb = _XF + 0.5 * U

            av = nd.map_coordinates(Asf, [ya, xa], order=3, mode='nearest', prefilter=False)
            bv = nd.map_coordinates(Bsf, [yb, xb], order=3, mode='nearest', prefilter=False)

            gxa = nd.map_coordinates(gxA, [ya, xa], order=1, mode='nearest')
            gya = nd.map_coordinates(gyA, [ya, xa], order=1, mode='nearest')
            gxb = nd.map_coordinates(gxB, [yb, xb], order=1, mode='nearest')
            gyb = nd.map_coordinates(gyB, [yb, xb], order=1, mode='nearest')

            gx = 0.5 * (gxa + gxb)
            gy = 0.5 * (gya + gyb)
            r = bv - av

            rms = np.sqrt(float((_W0 * r * r).sum()) / (_W0_SUM + 1e-12)) + 1e-9
            wr = 1.0 / (1.0 + (r / (csig * rms)) ** 2)
            w = _W0 * wr
            sw = float(w.sum())
            if not np.isfinite(sw) or sw < 1e-12:
                break
            w /= sw

            Huu = _node_matrix(w * gx * gx)
            Huv = _node_matrix(w * gx * gy)
            Hvv = _node_matrix(w * gy * gy)
            ru = _node_vector(w * gx * r)
            rv = _node_vector(w * gy * r)

            base = (float(np.trace(Huu)) + float(np.trace(Hvv))) / (2.0 * _NN)
            if not np.isfinite(base) or base < 1e-14:
                break

            if adaptive:
                cu = _R2C @ p[: _NN]
                cv = _R2C @ p[_NN:]
                med = float(np.median(np.abs(np.concatenate((cu, cv)))))
                delta = max(0.30, 2.5 * med)
                wu = 1.0 / np.sqrt(1.0 + (cu / delta) ** 2)
                wv = 1.0 / np.sqrt(1.0 + (cv / delta) ** 2)
                R2u = (_R2C.T * wu) @ _R2C
                R2v = (_R2C.T * wv) @ _R2C
                regu = base * (0.002 * _R1 + lam2 * R2u)
                regv = base * (0.002 * _R1 + lam2 * R2v)
            else:
                reg = base * (0.002 * _R1 + lam2 * _R2)
                regu = reg.copy()
                regv = reg.copy()

            regu[np.diag_indices(_NN)] += base * 1e-5
            regv[np.diag_indices(_NN)] += base * 1e-5

            H50 = np.empty((2 * _NN, 2 * _NN), float)
            H50[: _NN, : _NN] = Huu + regu
            H50[: _NN, _NN:] = Huv
            H50[_NN:, : _NN] = Huv.T
            H50[_NN:, _NN:] = Hvv + regv

            rhs = np.concatenate([
                ru + regu @ p[: _NN],
                rv + regv @ p[_NN:],
            ])

            try:
                dp = -np.linalg.solve(H50, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            dp = np.clip(dp, -clipv, clipv)
            p += dp
            p[: _NN] = np.clip(p[: _NN], -11.0, 11.0)
            p[_NN:] = np.clip(p[_NN:], -11.0, 11.0)

            if float(np.abs(dp).sum()) < 4e-3:
                break

    u_out = float(_CBASIS @ p[: _NN])
    v_out = float(_CBASIS @ p[_NN:])
    if not (np.isfinite(u_out) and np.isfinite(v_out)):
        return 0.0, 0.0
    return float(np.clip(u_out, -11.0, 11.0)), float(np.clip(v_out, -11.0, 11.0))
