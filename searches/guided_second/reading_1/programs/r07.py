import numpy as np
from scipy import ndimage as nd

_FULL = 128
_N = 64
_K = (_FULL - _N) // 2
_CX = (_N - 1) / 2.0
_CY = (_N - 1) / 2.0


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= float(np.median(D))
    return D


def _initial_shift(DA, DB, X, Y):
    r2 = (X - _CX) ** 2 + (Y - _CY) ** 2
    sw = np.exp(-r2 / (4.0 * 14.0 * 14.0))
    a = DA * sw
    b = DB * sw
    a -= a.mean()
    b -= b.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    c = _N // 2
    R = 10
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    iy = int(np.clip(iy, 1, 2 * R - 1))
    ix = int(np.clip(ix, 1, 2 * R - 1))
    gy = c - R + iy
    gx = c - R + ix
    sx = _p3(C[gy, gx - 1], C[gy, gx], C[gy, gx + 1])
    sy = _p3(C[gy - 1, gx], C[gy, gx], C[gy + 1, gx])
    return float(ix - R + sx), float(iy - R + sy)


def _affine_stage(DA, DB, p, blur, nit, X, Y, x, y, wsp, wsp_max):
    if blur > 0.0:
        a = nd.gaussian_filter(DA, blur, mode="nearest")
        b = nd.gaussian_filter(DB, blur, mode="nearest")
    else:
        a = DA
        b = DB
    Sa = nd.spline_filter(a, order=3, mode="nearest")
    Sb = nd.spline_filter(b, order=3, mode="nearest")

    for it in range(nit):
        U = p[0] + p[1] * x + p[2] * y
        V = p[3] + p[4] * x + p[5] * y
        xa = X - 0.5 * U
        ya = Y - 0.5 * V
        xb = X + 0.5 * U
        yb = Y + 0.5 * V

        wa = nd.map_coordinates(Sa, [ya, xa], order=3,
                                mode="nearest", prefilter=False)
        wb = nd.map_coordinates(Sb, [yb, xb], order=3,
                                mode="nearest", prefilter=False)

        valid = ((xa >= 1.0) & (xa <= _N - 2.0) &
                 (ya >= 1.0) & (ya <= _N - 2.0) &
                 (xb >= 1.0) & (xb <= _N - 2.0) &
                 (yb >= 1.0) & (yb <= _N - 2.0))
        res = wb - wa

        ctr = valid & (wsp > 0.02 * wsp_max)
        if not np.any(ctr):
            break
        rr = res[ctr]
        med = float(np.median(rr))
        mad = 1.4826 * float(np.median(np.abs(rr - med)))
        amp_img = 0.5 * (np.abs(wa[ctr]) + np.abs(wb[ctr]))
        amp = float(np.percentile(amp_img, 95.0))
        sc = max(mad, 0.08 * amp, 1e-5)

        wr = 1.0 / (1.0 + (res / (2.5 * sc)) ** 2)
        w = wsp * valid.astype(float) * wr
        if float(w.sum()) < 1e-12:
            break

        gya, gxa = np.gradient(wa)
        gyb, gxb = np.gradient(wb)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        M = np.stack(
            [gx, gx * x, gx * y, gy, gy * x, gy * y], axis=-1
        ).reshape(-1, 6)
        wf = w.ravel()
        rf = res.ravel()
        H = M.T @ (M * wf[:, None])
        rhs = M.T @ (wf * rf)

        tr = float(np.trace(H)) + 1e-12
        H = H + np.diag([
            1e-9 * tr, 4e-4 * tr, 4e-4 * tr,
            1e-9 * tr, 4e-4 * tr, 4e-4 * tr
        ])
        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break

        dp[0] = np.clip(dp[0], -1.5, 1.5)
        dp[3] = np.clip(dp[3], -1.5, 1.5)
        dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.6, 0.6)
        p = p + dp

        if it >= 1 and abs(dp[0]) + abs(dp[3]) < 2e-3:
            break

    return p


def _dense_stage(DA, DB, U, V, blur, nit, sigw, X, Y):
    if blur > 0.0:
        a = nd.gaussian_filter(DA, blur, mode="nearest")
        b = nd.gaussian_filter(DB, blur, mode="nearest")
    else:
        a = DA
        b = DB
    Sa = nd.spline_filter(a, order=3, mode="nearest")
    Sb = nd.spline_filter(b, order=3, mode="nearest")

    for it in range(nit):
        xa = X - 0.5 * U
        ya = Y - 0.5 * V
        xb = X + 0.5 * U
        yb = Y + 0.5 * V

        wa = nd.map_coordinates(Sa, [ya, xa], order=3,
                                mode="nearest", prefilter=False)
        wb = nd.map_coordinates(Sb, [yb, xb], order=3,
                                mode="nearest", prefilter=False)

        valid = ((xa >= 1.0) & (xa <= _N - 2.0) &
                 (ya >= 1.0) & (ya <= _N - 2.0) &
                 (xb >= 1.0) & (xb <= _N - 2.0) &
                 (yb >= 1.0) & (yb <= _N - 2.0))
        if int(valid.sum()) < 100:
            break

        res = wb - wa
        off = float(np.median(res[valid]))
        res = res - off

        amp_img = 0.5 * (np.abs(wa[valid]) + np.abs(wb[valid]))
        amp = float(np.percentile(amp_img, 95.0))
        if not np.isfinite(amp) or amp < 1e-8:
            break

        rr = res[valid]
        mad = 1.4826 * float(np.median(np.abs(rr - np.median(rr))))
        sc = max(mad, 0.20 * amp, 1e-6)
        wrob = 1.0 / (1.0 + (res / (4.0 * sc)) ** 2)
        wv = valid.astype(float) * wrob

        gya, gxa = np.gradient(wa)
        gyb, gxb = np.gradient(wb)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        Hxx = nd.gaussian_filter(wv * gx * gx, sigw,
                                 mode="nearest", truncate=2.5)
        Hxy = nd.gaussian_filter(wv * gx * gy, sigw,
                                 mode="nearest", truncate=2.5)
        Hyy = nd.gaussian_filter(wv * gy * gy, sigw,
                                 mode="nearest", truncate=2.5)
        bx = nd.gaussian_filter(wv * gx * res, sigw,
                                mode="nearest", truncate=2.5)
        by = nd.gaussian_filter(wv * gy * res, sigw,
                                mode="nearest", truncate=2.5)

        tr = Hxx + Hyy
        tiny = (0.02 * amp) ** 2 + 1e-14
        lam = 0.03 * tr + tiny
        Axx = Hxx + lam
        Ayy = Hyy + lam
        det = Axx * Ayy - Hxy * Hxy
        good = det > (1e-12 * (Axx + Ayy) ** 2 + 1e-18)

        dx = np.zeros_like(U)
        dy = np.zeros_like(V)
        dx[good] = -((Ayy[good] * bx[good] -
                      Hxy[good] * by[good]) / det[good])
        dy[good] = -((Axx[good] * by[good] -
                      Hxy[good] * bx[good]) / det[good])

        conf = tr / (tr + (0.04 * amp) ** 2 + 1e-14)
        dx *= conf
        dy *= conf

        dx = np.clip(dx, -0.8, 0.8)
        dy = np.clip(dy, -0.8, 0.8)
        dx = nd.gaussian_filter(dx, 1.0, mode="nearest", truncate=2.5)
        dy = nd.gaussian_filter(dy, 1.0, mode="nearest", truncate=2.5)

        U = U + 0.65 * dx
        V = V + 0.65 * dy

        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
            break

        duc = float(np.mean(0.65 * dx[27:37, 27:37]))
        dvc = float(np.mean(0.65 * dy[27:37, 27:37]))
        if it >= 1 and abs(duc) + abs(dvc) < 1.5e-3:
            break

    return U, V


def estimate(A, B, G):
    A = np.asarray(A, float)[_K:_K + _N, _K:_K + _N]
    B = np.asarray(B, float)[_K:_K + _N, _K:_K + _N]
    G = np.asarray(G, float)[_K:_K + _N, _K:_K + _N]

    DA = _prep(A, G)
    DB = _prep(B, G)

    Y, X = np.mgrid[:_N, :_N].astype(float)
    x = (X - _CX) / 10.0
    y = (Y - _CY) / 10.0
    r2 = (X - _CX) ** 2 + (Y - _CY) ** 2
    wsp = np.exp(-r2 / (2.0 * 9.5 * 9.5))
    wsp_max = float(wsp.max())

    u0, v0 = _initial_shift(DA, DB, X, Y)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    for blur, nit in ((2.2, 4), (1.0, 3), (0.0, 5)):
        p = _affine_stage(
            DA, DB, p, blur, nit, X, Y, x, y, wsp, wsp_max
        )

    U = p[0] + p[1] * x + p[2] * y
    V = p[3] + p[4] * x + p[5] * y

    U, V = _dense_stage(DA, DB, U, V, 0.6, 3, 6.5, X, Y)
    U, V = _dense_stage(DA, DB, U, V, 0.0, 4, 6.0, X, Y)

    u = float(np.mean(U[27:37, 27:37]))
    v = float(np.mean(V[27:37, 27:37]))
    return u, v
