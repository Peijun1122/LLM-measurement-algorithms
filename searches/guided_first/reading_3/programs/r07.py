import numpy as np
from scipy import ndimage as nd

_N = 128
_CX = 63.5
_COARSE = np.array([34.0, 54.0, 74.0, 94.0])
_MESH = np.array([28.0, 46.0, 64.0, 82.0, 100.0])
_MY, _MX = np.meshgrid(_MESH, _MESH, indexing='ij')
_MYF = _MY.ravel()
_MXF = _MX.ravel()
_CYP, _CXP = np.mgrid[59:69, 59:69].astype(float)

_PW = 36
_o = np.arange(_PW, dtype=float) - (_PW - 1) / 2.0
_PWW = np.exp(-(_o[:, None] ** 2 + _o[None, :] ** 2) / (2.0 * 10.5 * 10.5))
_PWW_SUM = float(_PWW.sum())
_SQRT_W = np.sqrt(_PWW)

_OFFX = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], float)
_OFFY = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], float)


def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    return P - nd.gaussian_filter(P, 5.0, mode="nearest")


def _detect(P):
    S = nd.gaussian_filter(P, 0.55, mode="nearest")
    D = nd.gaussian_filter(P, 0.9, mode="nearest") - nd.gaussian_filter(
        P, 2.2, mode="nearest"
    )
    sub = D[24:104, 24:104]
    med = float(np.median(sub))
    mad = float(np.median(np.abs(sub - med)))
    sd = 1.4826 * mad
    if not np.isfinite(sd) or sd < 1e-8:
        return (
            np.zeros(0, float),
            np.zeros(0, float),
            np.zeros(0, float),
        )

    mx = nd.maximum_filter(D, size=3, mode="nearest")
    reg = np.zeros(D.shape, bool)
    reg[28:101, 28:101] = True
    mask = reg & (D == mx) & (D > med + 2.5 * sd)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return (
            np.zeros(0, float),
            np.zeros(0, float),
            np.zeros(0, float),
        )

    n = ys.size
    patch = np.empty((n, 9), float)
    for k in range(9):
        patch[:, k] = S[ys + int(_OFFY[k]), xs + int(_OFFX[k])]
    base = patch.min(axis=1)
    w = np.maximum(patch - base[:, None], 0.0)
    sw = w.sum(axis=1)
    good = sw > 1e-10
    ox = np.zeros(n, float)
    oy = np.zeros(n, float)
    if np.any(good):
        ox[good] = (w[good] * _OFFX[None, :]).sum(axis=1) / sw[good]
        oy[good] = (w[good] * _OFFY[None, :]).sum(axis=1) / sw[good]
    xpos = xs.astype(float) + np.clip(ox, -0.75, 0.75)
    ypos = ys.astype(float) + np.clip(oy, -0.75, 0.75)
    q = (D[ys, xs] - med) / sd
    return xpos, ypos, q


def _parab(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _peak_from_patch(S):
    R = S.shape[0] // 2
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    if iy <= 0 or ix <= 0 or iy >= 2 * R or ix >= 2 * R:
        return 0.0, 0.0, 0.0
    peak = float(S[iy, ix])
    mn = float(S.mean())
    sd = float(S.std())
    if peak <= 0.0 or sd <= 1e-12:
        return 0.0, 0.0, 0.0
    q = (peak - mn) / sd
    ox = _parab(S[iy, ix - 1], peak, S[iy, ix + 1])
    oy = _parab(S[iy - 1, ix], peak, S[iy + 1, ix])
    return float(ix - R + ox), float(iy - R + oy), float(q)


def _block_corr(PA, PB, cy, cx):
    half = _PW // 2
    a = PA[cy - half:cy + half, cx - half:cx + half]
    b = PB[cy - half:cy + half, cx - half:cx + half]
    a = (a - float((a * _PWW).sum()) / _PWW_SUM) * _SQRT_W
    b = (b - float((b * _PWW).sum()) / _PWW_SUM) * _SQRT_W

    N = 64
    o = (N - _PW) // 2
    ap = np.zeros((N, N), float)
    bp = np.zeros((N, N), float)
    ap[o:o + _PW, o:o + _PW] = a
    bp[o:o + _PW, o:o + _PW] = b
    C = np.fft.fftshift(
        np.fft.irfft2(
            np.conj(np.fft.rfft2(ap)) * np.fft.rfft2(bp), s=(N, N)
        )
    )
    R = 10
    m = N // 2
    return _peak_from_patch(C[m - R:m + R + 1, m - R:m + R + 1])


def _global_corr(PA, PB):
    a0 = PA[20:108, 20:108]
    b0 = PB[20:108, 20:108]
    sz = a0.shape[0]
    yy, xx = np.mgrid[:sz, :sz].astype(float)
    c = (sz - 1) / 2.0
    r2 = (xx - c) ** 2 + (yy - c) ** 2
    w = np.exp(-r2 / (2.0 * 27.0 * 27.0))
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
        np.fft.irfft2(
            np.conj(np.fft.rfft2(ap)) * np.fft.rfft2(bp), s=(N, N)
        )
    )
    R = 10
    m = N // 2
    return _peak_from_patch(C[m - R:m + R + 1, m - R:m + R + 1])


def _eval_grid(G, y, x, coords):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    n = coords.size
    step = float(coords[1] - coords[0])
    first = float(coords[0])
    fy = np.clip((y - first) / step, 0.0, n - 1.000001)
    fx = np.clip((x - first) / step, 0.0, n - 1.000001)
    iy = np.floor(fy).astype(int)
    ix = np.floor(fx).astype(int)
    sy = fy - iy
    sx = fx - ix
    g00 = G[iy, ix]
    g01 = G[iy, ix + 1]
    g10 = G[iy + 1, ix]
    g11 = G[iy + 1, ix + 1]
    return (
        g00 * (1.0 - sy) * (1.0 - sx)
        + g01 * (1.0 - sy) * sx
        + g10 * sy * (1.0 - sx)
        + g11 * sy * sx
    )


def _grid_center_mean(U, V):
    uu = _eval_grid(U, _CYP, _CXP, _MESH)
    vv = _eval_grid(V, _CYP, _CXP, _MESH)
    return float(np.mean(uu)), float(np.mean(vv))


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    # Coarse exchange-symmetric correlation field on a 4x4 grid.
    U4 = np.zeros((4, 4), float)
    V4 = np.zeros((4, 4), float)
    Q4 = np.zeros((4, 4), float)
    for j in range(4):
        for i in range(4):
            du, dv, q = _block_corr(
                PA, PB, int(_COARSE[j]), int(_COARSE[i])
            )
            if np.isfinite(du) and np.isfinite(dv) and q > 0.9:
                if abs(du) < 10.5 and abs(dv) < 10.5:
                    U4[j, i] = du
                    V4[j, i] = dv
                    Q4[j, i] = q

    valid = (Q4 > 0.9) & (np.abs(U4) < 10.5) & (np.abs(V4) < 10.5)
    nval = int(valid.sum())

    gu, gv = 0.0, 0.0
    if nval < 3:
        gu, gv, gq = _global_corr(PA, PB)
        if not (np.isfinite(gu) and np.isfinite(gv) and gq > 0.5):
            gu, gv = 0.0, 0.0

    if nval == 0:
        U4[:] = gu
        V4[:] = gv
    else:
        gy, gx = np.mgrid[:4, :4].astype(float)
        for j in range(4):
            for i in range(4):
                if valid[j, i]:
                    continue
                if nval < 2:
                    U4[j, i] = gu
                    V4[j, i] = gv
                    continue
                ww = np.exp(
                    -((gy - j) ** 2 + (gx - i) ** 2) / (2.0 * 1.5 * 1.5)
                )
                ww *= valid * np.maximum(Q4, 0.1)
                sw = float(ww.sum())
                if sw > 1e-9:
                    U4[j, i] = float((ww * U4).sum()) / sw
                    V4[j, i] = float((ww * V4).sum()) / sw
                else:
                    U4[j, i] = gu
                    V4[j, i] = gv

    U = np.clip(_eval_grid(U4, _MY, _MX, _COARSE), -10.5, 10.5)
    V = np.clip(_eval_grid(V4, _MY, _MX, _COARSE), -10.5, 10.5)

    xa, ya, qa = _detect(PA)
    xb, yb, qb = _detect(PB)

    last_x = np.zeros(0, float)
    last_y = np.zeros(0, float)
    last_u = np.zeros(0, float)
    last_v = np.zeros(0, float)
    last_w = np.zeros(0, float)

    if xa.size >= 3 and xb.size >= 3:
        radii = (2.4, 1.6, 1.15, 0.95, 0.88)
        for it, rad in enumerate(radii):
            ua = _eval_grid(U, ya, xa, _MESH)
            va = _eval_grid(V, ya, xa, _MESH)
            xm0 = xa + 0.5 * ua
            ym0 = ya + 0.5 * va
            um = _eval_grid(U, ym0, xm0, _MESH)
            vm = _eval_grid(V, ym0, xm0, _MESH)

            px = xa + um
            py = ya + vm
            DX = xb[None, :] - px[:, None]
            DY = yb[None, :] - py[:, None]
            D2 = DX * DX + DY * DY

            jb = np.argmin(D2, axis=1)
            ib = np.argmin(D2, axis=0)
            ar = np.arange(xa.size)
            dmin = np.sqrt(D2[ar, jb])
            mutual = ib[jb] == ar
            sel = mutual & (dmin <= rad)
            if int(sel.sum()) < 5 and it == 0:
                sel = mutual & (dmin <= 4.2)
            if not np.any(sel):
                continue

            ii = np.nonzero(sel)[0]
            jj = jb[ii]
            dd = dmin[ii]
            dxs = xb[jj] - xa[ii]
            dys = yb[jj] - ya[ii]
            xms = 0.5 * (xa[ii] + xb[jj])
            yms = 0.5 * (ya[ii] + yb[jj])

            ucur = _eval_grid(U, yms, xms, _MESH)
            vcur = _eval_grid(V, yms, xms, _MESH)
            rx = dxs - ucur
            ry = dys - vcur
            rn = np.sqrt(rx * rx + ry * ry)
            sc = max(1.4826 * float(np.median(rn)), 0.10)
            rw = 1.0 / (1.0 + (rn / (2.5 * sc)) ** 2)

            qprod = np.sqrt(
                np.clip(qa[ii], 0.35, 6.0) * np.clip(qb[jj], 0.35, 6.0)
            )
            dscale = 0.90 if it > 0 else 1.7
            dw = 1.0 / (1.0 + (dd / dscale) ** 2)
            ww = qprod * dw * rw

            last_x = xms
            last_y = yms
            last_u = dxs
            last_v = dys
            last_w = qprod * dw

            K = np.exp(
                -(
                    (xms[:, None] - _MXF[None, :]) ** 2
                    + (yms[:, None] - _MYF[None, :]) ** 2
                )
                / (2.0 * 11.0 * 11.0)
            )
            den = K.T @ ww
            nu = K.T @ (ww * rx)
            nv = K.T @ (ww * ry)
            den = nd.gaussian_filter(den.reshape(5, 5), 0.6, mode="nearest")
            nu = nd.gaussian_filter(nu.reshape(5, 5), 0.6, mode="nearest")
            nv = nd.gaussian_filter(nv.reshape(5, 5), 0.6, mode="nearest")
            du = nu / (den + 0.55)
            dv = nv / (den + 0.55)
            du = np.clip(du, -2.5, 2.5)
            dv = np.clip(dv, -2.5, 2.5)
            U = np.clip(U + 0.85 * du, -10.5, 10.5)
            V = np.clip(V + 0.85 * dv, -10.5, 10.5)

    grid_u, grid_v = _grid_center_mean(U, V)

    if last_x.size < 4:
        return grid_u, grid_v

    r2c = (last_x - _CX) ** 2 + (last_y - _CX) ** 2
    n18 = int(np.sum(r2c <= 18.0 * 18.0))
    if n18 >= 70:
        sig = 10.5
    elif n18 >= 35:
        sig = 12.0
    elif n18 >= 15:
        sig = 14.0
    else:
        sig = 17.0

    X = (last_x - _CX) / 10.0
    Y = (last_y - _CX) / 10.0
    w0 = np.exp(-r2c / (2.0 * sig * sig)) * last_w
    sw0 = float(w0.sum())
    neff = sw0 * sw0 / (float((w0 * w0).sum()) + 1e-12)
    if not np.isfinite(neff) or neff < 3.0 or sw0 < 1e-9:
        return grid_u, grid_v

    use_quad = neff >= 9.0
    if use_quad:
        Bm = np.stack(
            [np.ones_like(X), X, Y, X * X, X * Y, Y * Y], axis=1
        )
        base_fac = np.array(
            [0.0, 1e-3, 1e-3, 0.045, 0.045, 0.045], float
        )
    else:
        Bm = np.stack([np.ones_like(X), X, Y], axis=1)
        base_fac = np.array([0.0, 1e-3, 1e-3], float)

    robust = np.ones_like(w0)
    cu = np.zeros(Bm.shape[1], float)
    cv = np.zeros(Bm.shape[1], float)

    for _ in range(3):
        ww = w0 * robust
        H = Bm.T @ (Bm * ww[:, None])
        ru = Bm.T @ (ww * last_u)
        rv = Bm.T @ (ww * last_v)
        base = float(np.trace(H)) / Bm.shape[1]
        if not np.isfinite(base) or base < 1e-14:
            return grid_u, grid_v
        Hreg = H.copy()
        Hreg[np.diag_indices(Bm.shape[1])] += base * base_fac
        Hreg[0, 0] += base * 1e-9
        try:
            cu = np.linalg.solve(Hreg, ru)
            cv = np.linalg.solve(Hreg, rv)
        except np.linalg.LinAlgError:
            return grid_u, grid_v
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            return grid_u, grid_v

        resu = last_u - Bm @ cu
        resv = last_v - Bm @ cv
        rn = np.sqrt(resu * resu + resv * resv)
        sc = max(1.4826 * float(np.median(rn)), 0.08)
        robust = 1.0 / (1.0 + (rn / (2.5 * sc)) ** 2)

    if use_quad:
        u_out = float(cu[0] + (cu[3] + cu[5]) * 0.0825)
        v_out = float(cv[0] + (cv[3] + cv[5]) * 0.0825)
    else:
        u_out = float(cu[0])
        v_out = float(cv[0])

    if (
        not np.isfinite(u_out)
        or not np.isfinite(v_out)
        or abs(u_out - grid_u) > 3.0
        or abs(v_out - grid_v) > 3.0
    ):
        u_out, v_out = grid_u, grid_v

    return float(np.clip(u_out, -11.0, 11.0)), float(
        np.clip(v_out, -11.0, 11.0)
    )
