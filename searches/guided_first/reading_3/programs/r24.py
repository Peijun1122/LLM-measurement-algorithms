import numpy as np
from scipy import ndimage as nd

_CENTER = 63.5
_CROP = 48
_GRID = 5
_NN = _GRID * _GRID
_NODE0 = 39.5
_SPACE = 12.0

_Y, _X = np.mgrid[40:88, 40:88].astype(float)
_YF, _XF = _Y.ravel(), _X.ravel()


def _make_sparse(Y, X):
    vy = np.asarray(Y, float).ravel()
    vx = np.asarray(X, float).ravel()
    lim = _GRID - 1.0 - 1e-9
    gy = np.clip((vy - _NODE0) / _SPACE, 0.0, lim)
    gx = np.clip((vx - _NODE0) / _SPACE, 0.0, lim)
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
    ], axis=1).astype(float)
    return nidx, bw


_NIDX, _BW = _make_sparse(_Y, _X)
_NIDX_FLAT = _NIDX.ravel().astype(np.int64)
_BW_FLAT = _BW.ravel()
_PAIR_IDX = (
    _NIDX[:, :, None] * _NN + _NIDX[:, None, :]
).reshape(-1).astype(np.int64)
_WPROD_FLAT = (
    _BW[:, :, None] * _BW[:, None, :]
).reshape(-1).astype(float)

_CY, _CX = np.mgrid[59:69, 59:69].astype(float)
_CN, _CB = _make_sparse(_CY, _CX)
_CBASIS = (
    np.bincount(_CN.ravel(), weights=_CB.ravel(), minlength=_NN)
    .astype(float) / 100.0
)

_DX = (_X - _CENTER).ravel()
_DY = (_Y - _CENTER).ravel()
_R2 = _DX * _DX + _DY * _DY
_W0 = np.exp(-_R2 / (2.0 * 13.0 * 13.0))
_W0_SUM = float(_W0.sum()) + 1e-12


def _make_rows():
    r1_rows = []
    r2_rows = []

    def add(lst, idx, coef, weight=1.0):
        v = np.zeros(_NN, float)
        for k, c in zip(idx, coef):
            v[k] += c
        lst.append(v * np.sqrt(weight))

    for j in range(_GRID):
        for i in range(1, _GRID - 1):
            dx = float(j - 2)
            dy = float(i - 2)
            wgt = 0.54 + 0.141 * (dx * dx + dy * dy)
            add(r2_rows, [j * _GRID + i - 1, j * _GRID + i,
                          j * _GRID + i + 1], [1.0, -2.0, 1.0], wgt)
        for i in range(_GRID - 1):
            add(r1_rows, [j * _GRID + i, j * _GRID + i + 1],
                [-1.0, 1.0])

    for i in range(_GRID):
        for j in range(1, _GRID - 1):
            dx = float(j - 2)
            dy = float(i - 2)
            wgt = 0.54 + 0.141 * (dx * dx + dy * dy)
            add(r2_rows, [(j - 1) * _GRID + i, j * _GRID + i,
                          (j + 1) * _GRID + i], [1.0, -2.0, 1.0], wgt)
        for j in range(_GRID - 1):
            add(r1_rows, [j * _GRID + i, (j + 1) * _GRID + i],
                [-1.0, 1.0])

    for j in range(_GRID - 1):
        for i in range(_GRID - 1):
            dx = float(j + 0.5 - 2.0)
            dy = float(i + 0.5 - 2.0)
            wgt = 0.54 + 0.141 * (dx * dx + dy * dy)
            add(r2_rows,
                [j * _GRID + i, j * _GRID + i + 1,
                 (j + 1) * _GRID + i, (j + 1) * _GRID + i + 1],
                [1.0, -1.0, -1.0, 1.0], wgt)

    a1 = np.asarray(r1_rows, float)
    a2 = np.asarray(r2_rows, float)
    return a1.T @ a1, a2.T @ a2


_R1M, _R2M = _make_rows()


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


def _field(p):
    return (_BW * p[_NIDX]).sum(axis=1)


def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    return P - nd.gaussian_filter(P, 6.0, mode='nearest')


def _density(P):
    c = P[40:88, 40:88]
    med = float(np.median(c))
    mad = float(np.median(np.abs(c - med)))
    if mad < 1e-9:
        mad = float(np.std(c))
    if mad < 1e-9:
        return 0.0
    thr = med + 4.0 * 1.4826 * mad
    mx = nd.maximum_filter(c, size=3, mode='nearest')
    cnt = int(np.count_nonzero((c == mx) & (c > thr)))
    return cnt * 100.0 / (48.0 * 48.0)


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
    return float(ix - R + ox), float(iy - R + oy), q


_PW = 36
_PCO = np.arange(_PW, dtype=float) - (_PW - 1) / 2.0
_PWW = np.outer(
    np.exp(-(_PCO * _PCO) / (2.0 * 9.5 * 9.5)),
    np.exp(-(_PCO * _PCO) / (2.0 * 9.5 * 9.5)),
)
_PWW_SUM = float(_PWW.sum()) + 1e-12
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
        np.fft.irfft2(np.conj(np.fft.rfft2(ap)) * np.fft.rfft2(bp), s=(N, N))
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
        if (np.isfinite(gu) and np.isfinite(gv)) and gq > 0.5:
            return (np.full(_NN, np.clip(gu, -9.5, 9.5)),
                    np.full(_NN, np.clip(gv, -9.5, 9.5)))

    if nval == 0:
        return np.zeros(_NN, float), np.zeros(_NN, float)

    if np.any(~valid):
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

    return (np.clip(U.ravel(), -9.5, 9.5),
            np.clip(V.ravel(), -9.5, 9.5))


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
    ra = np.sqrt(float(np.mean(PA[qsl, qsl] ** 2)))
    rb = np.sqrt(float(np.mean(PB[qsl, qsl] ** 2)))
    if (not np.isfinite(ra)) or (not np.isfinite(rb)):
        return 0.0, 0.0
    if ra < 1e-10 or rb < 1e-10:
        return 0.0, 0.0

    ratio = ra / rb
    if 0.25 < ratio < 4.0:
        PA /= ra
        PB /= rb
    else:
        sc = np.sqrt(0.5 * (ra * ra + rb * rb))
        PA /= sc
        PB /= sc

    dens = 0.5 * (_density(PA) + _density(PB))
    tdens = float(np.clip((dens - 1.5) / 3.0, 0.0, 1.0))

    sig_fin = 13.0 - 1.5 * tdens
    w_fin = np.exp(-_R2 / (2.0 * sig_fin * sig_fin))
    w_fin_sum = float(w_fin.sum()) + 1e-12

    pu, pv = _initial_grid(PA, PB)
    p = np.concatenate([pu, pv]).astype(float)

    stages = (
        (1.40, 4, 0.062, 2.50, 1.00, False),
        (0.70, 4, 0.028, 2.20, 1.00, False),
        (0.00, 5, 0.0115, 2.15, 0.80, True),
    )

    for sig, iters, lam2, csig, clipv, final_robust in stages:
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

        lam2_use = lam2 * (1.0 - 0.12 * tdens) if final_robust else lam2

        for it in range(iters):
            U = _field(p[:_NN])
            V = _field(p[_NN:])

            ya = _YF - 0.5 * V
            xa = _XF - 0.5 * U
            yb = _YF + 0.5 * V
            xb = _XF + 0.5 * U

            av2d = nd.map_coordinates(
                Asf, [ya, xa], order=3, mode='nearest', prefilter=False
            ).reshape(_CROP, _CROP)
            bv2d = nd.map_coordinates(
                Bsf, [yb, xb], order=3, mode='nearest', prefilter=False
            ).reshape(_CROP, _CROP)

            gxa = nd.map_coordinates(gxA, [ya, xa], order=1, mode='nearest')
            gya = nd.map_coordinates(gyA, [ya, xa], order=1, mode='nearest')
            gxb = nd.map_coordinates(gxB, [yb, xb], order=1, mode='nearest')
            gyb = nd.map_coordinates(gyB, [yb, xb], order=1, mode='nearest')

            gx = 0.5 * (gxa + gxb)
            gy = 0.5 * (gya + gyb)
            r = bv2d.ravel() - av2d.ravel()

            use_narrow = final_robust and it >= iters - 2
            if use_narrow:
                wref = w_fin
                wref_sum = w_fin_sum
            else:
                wref = _W0
                wref_sum = _W0_SUM

            base_w = wref
            if use_narrow:
                ea = nd.gaussian_filter(av2d * av2d, 1.6,
                                        mode='nearest').ravel()
                eb = nd.gaussian_filter(bv2d * bv2d, 1.6,
                                        mode='nearest').ravel()
                floor = 0.05 * 0.5 * float(np.mean(ea) + np.mean(eb)) + 1e-12
                support = np.sqrt(
                    (np.minimum(ea, eb) + floor) /
                    (np.maximum(ea, eb) + floor)
                )
                msup = float((wref * support).sum()) / wref_sum
                gate = float(np.clip((0.93 - msup) / 0.18, 0.0, 1.0))
                if gate > 0.0:
                    base_w = wref * (1.0 - 0.78 * gate * (1.0 - support))

            rms = np.sqrt(
                float((wref * r * r).sum()) / wref_sum
            ) + 1e-9

            if final_robust:
                gq = base_w * (gx * gx + gy * gy)
                smed = _weighted_median_abs(r, gq)
                scale = max(smed, 0.05 * rms, 1e-6)
                wr = 1.0 / (1.0 + (r / (csig * scale)) ** 2)
            else:
                wr = 1.0 / (1.0 + (r / (csig * rms)) ** 2)

            w = base_w * wr
            sw = float(w.sum())
            if (not np.isfinite(sw)) or sw < 1e-12:
                break
            w /= sw

            Huu = _node_matrix(w * gx * gx)
            Huv = _node_matrix(w * gx * gy)
            Hvv = _node_matrix(w * gy * gy)
            ru = _node_vector(w * gx * r)
            rv = _node_vector(w * gy * r)

            base = (float(np.trace(Huu)) + float(np.trace(Hvv))) / (2.0 * _NN)
            if (not np.isfinite(base)) or base < 1e-14:
                break

            reg = base * (0.002 * _R1M + lam2_use * _R2M)
            reg[np.diag_indices(_NN)] += base * 1e-5

            H = np.empty((2 * _NN, 2 * _NN), float)
            H[:_NN, :_NN] = Huu + reg
            H[:_NN, _NN:] = Huv
            H[_NN:, :_NN] = Huv.T
            H[_NN:, _NN:] = Hvv + reg

            rhs = np.concatenate([
                ru + reg @ p[:_NN],
                rv + reg @ p[_NN:],
            ])

            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            dp = np.clip(dp, -clipv, clipv)
            p += dp
            p[:_NN] = np.clip(p[:_NN], -11.0, 11.0)
            p[_NN:] = np.clip(p[_NN:], -11.0, 11.0)

            if float(np.abs(dp).sum()) < 2e-3:
                break

    u_out = float(_CBASIS @ p[:_NN])
    v_out = float(_CBASIS @ p[_NN:])
    if not (np.isfinite(u_out) and np.isfinite(v_out)):
        return 0.0, 0.0
    return float(np.clip(u_out, -11.0, 11.0)), float(np.clip(v_out, -11.0, 11.0))
