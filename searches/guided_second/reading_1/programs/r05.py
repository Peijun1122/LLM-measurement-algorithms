import numpy as np
from scipy import ndimage as nd

_F = 128
_N = 80
_K = 24
_CX = 39.5
_CY = 39.5


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _background_free(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    return D - float(np.median(D))


def _initial_shift(DA, DB, X, Y):
    r2 = (X - _CX) ** 2 + (Y - _CY) ** 2
    sw = np.exp(-r2 / (4.0 * 13.0 * 13.0))
    a = DA * sw
    b = DB * sw
    a = a - a.mean()
    b = b - b.mean()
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


def _tent(coord, nodes):
    h = nodes[1] - nodes[0]
    u = np.clip(coord, nodes[0], nodes[-1])
    return np.maximum(0.0, 1.0 - np.abs(u[:, None] - nodes[None, :]) / h)


def _diff_matrix(n, order):
    if order == 1:
        D = np.zeros((n - 1, n), float)
        for i in range(n - 1):
            D[i, i] = -1.0
            D[i, i + 1] = 1.0
        return D
    if order == 2:
        D = np.zeros((n - 2, n), float)
        for i in range(n - 2):
            D[i, i] = 1.0
            D[i, i + 1] = -2.0
            D[i, i + 2] = 1.0
        return D
    raise ValueError


def estimate(A, B, G):
    A = np.asarray(A, float)[_K:_K + _N, _K:_K + _N]
    B = np.asarray(B, float)[_K:_K + _N, _K:_K + _N]
    G = np.asarray(G, float)[_K:_K + _N, _K:_K + _N]

    DA = _background_free(A, G)
    DB = _background_free(B, G)

    Y, X = np.mgrid[:_N, :_N].astype(float)
    r2 = (X - _CX) ** 2 + (Y - _CY) ** 2

    # Five control points per axis, symmetric about the measurement centre.
    nodes = np.array([-24.0, -12.0, 0.0, 12.0, 24.0])
    Bx = _tent((X - _CX).ravel(), nodes)
    By = _tent((Y - _CY).ravel(), nodes)
    Bfull = (By[:, :, None] * Bx[:, None, :]).reshape(_N * _N, 25)

    # Basis average over the central 10x10 pixel block.
    yc, xc = np.mgrid[35:45, 35:45].astype(float)
    Bcx = _tent((xc - _CX).ravel(), nodes)
    Bcy = _tent((yc - _CY).ravel(), nodes)
    Bc = (Bcy[:, :, None] * Bcx[:, None, :]).reshape(100, 25)
    Bmean = Bc.mean(axis=0)

    # Smoothness penalty: second differences, weak first differences and twist.
    D1 = _diff_matrix(5, 1)
    D2 = _diff_matrix(5, 2)
    I5 = np.eye(5)
    Dxx = np.kron(I5, D2)
    Dyy = np.kron(D2, I5)
    Dxy = np.kron(D1, D1)
    G1x = np.kron(I5, D1)
    G1y = np.kron(D1, I5)
    P = (Dxx.T @ Dxx + Dyy.T @ Dyy
         + 0.25 * (Dxy.T @ Dxy)
         + 0.03 * (G1x.T @ G1x + G1y.T @ G1y))
    P += 1e-8 * np.eye(25)

    u0, v0 = _initial_shift(DA, DB, X, Y)
    cU = np.full(25, u0, float)
    cV = np.full(25, v0, float)

    wsp = np.exp(-r2 / (2.0 * 10.8 * 10.8))
    wsp_max = float(wsp.max())
    Pblock = np.zeros((50, 50), float)
    Pblock[:25, :25] = P
    Pblock[25:, 25:] = P

    schedule = (
        (2.0, 4, 4e-3),
        (1.0, 4, 3e-3),
        (0.45, 4, 2e-3),
        (0.0, 5, 1.5e-3),
    )

    for sg, nit, eps in schedule:
        if sg > 0.0:
            a = nd.gaussian_filter(DA, sg, mode="nearest")
            b = nd.gaussian_filter(DB, sg, mode="nearest")
        else:
            a = DA
            b = DB

        Sa = nd.spline_filter(a, order=3, mode="nearest")
        Sb = nd.spline_filter(b, order=3, mode="nearest")

        for it in range(nit):
            U = (Bfull @ cU).reshape(_N, _N)
            V = (Bfull @ cV).reshape(_N, _N)

            xa = X - 0.5 * U
            ya = Y - 0.5 * V
            xb = X + 0.5 * U
            yb = Y + 0.5 * V

            wa = nd.map_coordinates(
                Sa, [ya, xa], order=3, mode="nearest", prefilter=False
            )
            wb = nd.map_coordinates(
                Sb, [yb, xb], order=3, mode="nearest", prefilter=False
            )

            valid = (
                (xa >= 1.0) & (xa <= _N - 2.0) &
                (ya >= 1.0) & (ya <= _N - 2.0) &
                (xb >= 1.0) & (xb <= _N - 2.0) &
                (yb >= 1.0) & (yb <= _N - 2.0)
            )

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

            w = wsp * valid.astype(float) / (1.0 + (res / (2.5 * sc)) ** 2)
            if float(w.sum()) < 1e-12:
                break

            gya, gxa = np.gradient(wa)
            gyb, gxb = np.gradient(wb)
            gx = 0.5 * (gxa + gxb)
            gy = 0.5 * (gya + gyb)

            act = (w.ravel() > 1e-10)
            if int(act.sum()) < 60:
                break
            Ba = Bfull[act]
            wr = w.ravel()[act]
            gxr = gx.ravel()[act]
            gyr = gy.ravel()[act]
            rr = res.ravel()[act]

            Huu = (Ba * (wr * gxr * gxr)[:, None]).T @ Ba
            Hvv = (Ba * (wr * gyr * gyr)[:, None]).T @ Ba
            Huv = (Ba * (wr * gxr * gyr)[:, None]).T @ Ba

            H = np.empty((50, 50), float)
            H[:25, :25] = Huu
            H[25:, 25:] = Hvv
            H[:25, 25:] = Huv
            H[25:, :25] = Huv.T

            rhsU = Ba.T @ (wr * gxr * rr)
            rhsV = Ba.T @ (wr * gyr * rr)
            rhs = np.concatenate([rhsU, rhsV])

            trH = float(np.trace(H))
            if not np.isfinite(trH) or trH <= 1e-16:
                break
            lam = eps * trH / (float(np.trace(P)) + 1e-12)
            H = H + lam * Pblock
            H = H + np.diag(np.full(50, 1e-9 * trH / 50.0 + 1e-12))

            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            dpU = np.clip(dp[:25], -0.6, 0.6)
            dpV = np.clip(dp[25:], -0.6, 0.6)
            cU = cU + dpU
            cV = cV + dpV

            duc = float(Bmean @ dpU)
            dvc = float(Bmean @ dpV)
            if it >= 1 and abs(duc) + abs(dvc) < 1.5e-3:
                break

    return float(Bmean @ cU), float(Bmean @ cV)
