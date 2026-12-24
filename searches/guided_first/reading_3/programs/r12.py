import numpy as np
from scipy import ndimage as nd

_CENTER = 63.5
_NN = 25

# Coarse control net: 5x5 nodes, 12 px spacing, covering global coords 40..87.
_C_NODE0 = 39.5
_C_SPACE = 12.0

# Fine control net: 5x5 nodes, 8 px spacing, covering global coords 48..79.
_F_NODE0 = 47.5
_F_SPACE = 8.0


def _basis(Y, X, n, node0, spacing):
    vy = np.asarray(Y, float).ravel()
    vx = np.asarray(X, float).ravel()
    lim = n - 1.0 - 1e-9
    gy = np.clip((vy - node0) / spacing, 0.0, lim)
    gx = np.clip((vx - node0) / spacing, 0.0, lim)
    iy = np.floor(gy).astype(np.int32)
    ix = np.floor(gx).astype(np.int32)
    sy = gy - iy
    sx = gx - ix
    rows = np.arange(vy.size)
    B = np.zeros((vy.size, n * n), float)
    B[rows, iy * n + ix] += (1.0 - sy) * (1.0 - sx)
    B[rows, iy * n + ix + 1] += (1.0 - sy) * sx
    B[rows, (iy + 1) * n + ix] += sy * (1.0 - sx)
    B[rows, (iy + 1) * n + ix + 1] += sy * sx
    return B


# Coarse pixel grid and basis.
_YC, _XC = np.mgrid[40:88, 40:88].astype(float)
_YCF = _YC.ravel()
_XCF = _XC.ravel()
_BC = _basis(_YC, _XC, 5, _C_NODE0, _C_SPACE)

# Fine pixel grid and basis.
_YF, _XF = np.mgrid[48:80, 48:80].astype(float)
_YFF = _YF.ravel()
_XFF = _XF.ravel()
_BF = _basis(_YF, _XF, 5, _F_NODE0, _F_SPACE)

# Central 10x10 evaluation weights for coarse and fine nets.
_CY, _CX = np.mgrid[59:69, 59:69].astype(float)
_CB_F = _basis(_CY, _CX, 5, _F_NODE0, _F_SPACE).mean(axis=0)
_CB_C = _basis(_CY, _CX, 5, _C_NODE0, _C_SPACE).mean(axis=0)

# Projection from coarse node values to fine node values.
_fnode = _F_NODE0 + np.arange(5, dtype=float) * _F_SPACE
_FNY, _FNX = np.meshgrid(_fnode, _fnode, indexing='ij')
_PROJ = _basis(_FNY, _FNX, 5, _C_NODE0, _C_SPACE)


# Regularizers on the 5x5 control net.
def _add_row(R, idx, coef):
    idx = np.asarray(idx, int)
    coef = np.asarray(coef, float)
    R[np.ix_(idx, idx)] += np.outer(coef, coef)


_R1 = np.zeros((_NN, _NN), float)
_R2 = np.zeros((_NN, _NN), float)

for j in range(5):
    for i in range(1, 4):
        _add_row(_R2, [j * 5 + i - 1, j * 5 + i, j * 5 + i + 1],
                 [1.0, -2.0, 1.0])
    for i in range(4):
        _add_row(_R1, [j * 5 + i, j * 5 + i + 1], [-1.0, 1.0])

for i in range(5):
    for j in range(1, 4):
        _add_row(_R2, [(j - 1) * 5 + i, j * 5 + i, (j + 1) * 5 + i],
                 [1.0, -2.0, 1.0])
    for j in range(4):
        _add_row(_R1, [j * 5 + i, (j + 1) * 5 + i], [-1.0, 1.0])

for j in range(4):
    for i in range(4):
        _add_row(
            _R2,
            [j * 5 + i, j * 5 + i + 1,
             (j + 1) * 5 + i, (j + 1) * 5 + i + 1],
            [1.0, -1.0, -1.0, 1.0],
        )


def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    return P - nd.gaussian_filter(P, 5.5, mode='nearest')


def _parabola(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.65, 0.65))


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


# Gaussian weighted block-correlation initialization.
_PW = 36
_pco = np.arange(_PW, dtype=float) - (_PW - 1) / 2.0
_PWW = np.outer(
    np.exp(-_pco * _pco / (2.0 * 9.5 * 9.5)),
    np.exp(-_pco * _pco / (2.0 * 9.5 * 9.5)),
)
_PWWS = float(_PWW.sum()) + 1e-12
_SQRT_PWW = np.sqrt(_PWW)


def _block_corr(PA, PB, sy0, sx0, R=10):
    a = PA[sy0:sy0 + _PW, sx0:sx0 + _PW]
    b = PB[sy0:sy0 + _PW, sx0:sx0 + _PW]
    a = (a - float((a * _PWW).sum()) / _PWWS) * _SQRT_PWW
    b = (b - float((b * _PWW).sum()) / _PWWS) * _SQRT_PWW

    N = 64
    o = (N - _PW) // 2
    ap = np.zeros((N, N), float)
    bp = np.zeros((N, N), float)
    ap[o:o + _PW, o:o + _PW] = a
    bp[o:o + _PW, o:o + _PW] = b

    C = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(ap)) * np.fft.rfft2(bp),
                      s=(N, N))
    )
    mid = N // 2
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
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
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 27.0 * 27.0))
    sw = float(w.sum()) + 1e-12
    sr = np.sqrt(w)
    a = (a0 - float((a0 * w).sum()) / sw) * sr
    b = (b0 - float((b0 * w).sum()) / sw) * sr

    N = 128
    o = (N - sz) // 2
    ap = np.zeros((N, N), float)
    bp = np.zeros((N, N), float)
    ap[o:o + sz, o:o + sz] = a
    bp[o:o + sz, o:o + sz] = b

    C = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(ap)) * np.fft.rfft2(bp),
                      s=(N, N))
    )
    R = 12
    mid = N // 2
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    u1, v1, q1 = _peak_search(S, R)
    u2, v2, q2 = _peak_search(S[::-1, ::-1], R)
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
    nval = int(valid.sum())

    if nval < 2:
        gu, gv, gq = _global_corr(PA, PB)
        if not (np.isfinite(gu) and np.isfinite(gv)) or gq < 0.5:
            gu, gv = 0.0, 0.0
        U[:] = np.clip(gu, -9.5, 9.5)
        V[:] = np.clip(gv, -9.5, 9.5)
    else:
        gy, gx = np.mgrid[:5, :5].astype(float)
        for j in range(5):
            for i in range(5):
                if valid[j, i]:
                    continue
                ww = np.exp(-((gy - j) ** 2 + (gx - i) ** 2) /
                            (2.0 * 1.4 * 1.4))
                ww *= valid * np.maximum(Q, 0.1)
                s = float(ww.sum())
                if s > 1e-9:
                    U[j, i] = float((ww * U).sum()) / s
                    V[j, i] = float((ww * V).sum()) / s
                else:
                    U[j, i] = float(np.median(U[valid]))
                    V[j, i] = float(np.median(V[valid]))
        U = np.clip(U, -9.5, 9.5)
        V = np.clip(V, -9.5, 9.5)

    return U.ravel(), V.ravel()


def _density(PA, PB):
    def one(P):
        a = P[20:108, 20:108]
        D = (nd.gaussian_filter(a, 0.60, mode='nearest') -
             nd.gaussian_filter(a, 2.10, mode='nearest'))
        med = float(np.median(D))
        mad = float(np.median(np.abs(D - med)))
        sd = 1.4826 * mad
        if not np.isfinite(sd) or sd < 1e-8:
            return 0.0
        mx = nd.maximum_filter(D, size=3, mode='nearest')
        cnt = int(np.sum((D == mx) & (D > med + 3.0 * sd) & (D > 0.0)))
        return 100.0 * cnt / float(a.size)

    return 0.5 * (one(PA) + one(PB))


def _stage(PA, PB, p, basis, Yf, Xf, sig, iters, sigw, lam2, csig, clipv):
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

    dx = Xf - _CENTER
    dy = Yf - _CENTER
    W0 = np.exp(-(dx * dx + dy * dy) / (2.0 * sigw * sigw))
    W0s = float(W0.sum()) + 1e-12
    Bmat = basis

    for _ in range(iters):
        pu = p[:_NN]
        pv = p[_NN:]
        U = Bmat @ pu
        V = Bmat @ pv

        ya = Yf - 0.5 * V
        xa = Xf - 0.5 * U
        yb = Yf + 0.5 * V
        xb = Xf + 0.5 * U

        av = nd.map_coordinates(Asf, [ya, xa], order=3,
                                mode='nearest', prefilter=False)
        bv = nd.map_coordinates(Bsf, [yb, xb], order=3,
                                mode='nearest', prefilter=False)

        gxa = nd.map_coordinates(gxA, [ya, xa], order=1, mode='nearest')
        gya = nd.map_coordinates(gyA, [ya, xa], order=1, mode='nearest')
        gxb = nd.map_coordinates(gxB, [yb, xb], order=1, mode='nearest')
        gyb = nd.map_coordinates(gyB, [yb, xb], order=1, mode='nearest')

        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)
        r = bv - av

        rms = np.sqrt(float((W0 * r * r).sum()) / W0s) + 1e-9
        wr = 1.0 / (1.0 + (r / (csig * rms)) ** 2)
        w = W0 * wr
        sw = float(w.sum())
        if not np.isfinite(sw) or sw < 1e-12:
            break
        w /= sw

        Huu = Bmat.T @ (Bmat * (w * gx * gx)[:, None])
        Huv = Bmat.T @ (Bmat * (w * gx * gy)[:, None])
        Hvv = Bmat.T @ (Bmat * (w * gy * gy)[:, None])

        ru = Bmat.T @ (w * gx * r)
        rv = Bmat.T @ (w * gy * r)

        base = (float(np.trace(Huu)) + float(np.trace(Hvv))) / 50.0
        if not np.isfinite(base) or base < 1e-14:
            break

        reg = base * (0.002 * _R1 + lam2 * _R2)
        reg[np.diag_indices(_NN)] += base * 1e-5

        H = np.empty((50, 50), float)
        H[:25, :25] = Huu + reg
        H[:25, 25:] = Huv
        H[25:, :25] = Huv.T
        H[25:, 25:] = Hvv + reg

        rhs = np.concatenate([ru + reg @ pu, rv + reg @ pv])

        try:
            dp = -np.linalg.solve(H, rhs)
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

    return p


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    qsl = slice(20, 108)
    scA = float(np.sqrt(np.mean(PA[qsl, qsl] ** 2)))
    scB = float(np.sqrt(np.mean(PB[qsl, qsl] ** 2)))
    if (not np.isfinite(scA + scB)) or scA < 1e-10 or scB < 1e-10:
        return 0.0, 0.0
    PA /= scA
    PB /= scB

    dens = float(np.clip(_density(PA, PB), 0.0, 20.0))
    lam_scale = float(np.clip(3.0 / (dens + 1.0), 0.7, 2.3))
    sig_coarse = float(np.clip(13.5 - 0.20 * dens, 10.8, 13.2))
    sig_fine = float(np.clip(10.5 - 0.30 * dens, 7.0, 10.0))

    U0, V0 = _initial_grid(PA, PB)
    p = np.concatenate([U0, V0]).astype(float)
    fallback_u = float(_CB_C @ U0)
    fallback_v = float(_CB_C @ V0)

    # One coarse wide-context pass.
    p = _stage(PA, PB, p, _BC, _YCF, _XCF,
               sig=1.40, iters=5, sigw=sig_coarse,
               lam2=0.055 * lam_scale, csig=2.60, clipv=1.0)

    # Project coarse control net onto the compact central fine net.
    p_c = p.copy()
    pu_f = _PROJ @ p_c[:25]
    pv_f = _PROJ @ p_c[25:]
    p = np.concatenate([pu_f, pv_f]).astype(float)

    # Two fine central passes, first smoothed and then at full resolution.
    p = _stage(PA, PB, p, _BF, _YFF, _XFF,
               sig=0.70, iters=4, sigw=sig_fine,
               lam2=0.028 * lam_scale, csig=2.20, clipv=1.0)

    p = _stage(PA, PB, p, _BF, _YFF, _XFF,
               sig=0.00, iters=5, sigw=max(6.5, 0.95 * sig_fine),
               lam2=0.016 * lam_scale, csig=1.90, clipv=0.8)

    u_out = float(_CB_F @ p[:25])
    v_out = float(_CB_F @ p[25:])

    u_coarse = float(_CB_C @ p_c[:25])
    v_coarse = float(_CB_C @ p_c[25:])

    if (not np.isfinite(u_out) or not np.isfinite(v_out) or
            abs(u_out - u_coarse) > 5.5 or abs(v_out - v_coarse) > 5.5):
        if np.isfinite(u_coarse) and np.isfinite(v_coarse):
            u_out, v_out = u_coarse, v_coarse
        else:
            u_out, v_out = fallback_u, fallback_v

    if not np.isfinite(u_out) or not np.isfinite(v_out):
        return 0.0, 0.0
    return float(np.clip(u_out, -11.0, 11.0)), float(np.clip(v_out, -11.0, 11.0))
