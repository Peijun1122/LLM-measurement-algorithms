import numpy as np
from scipy import ndimage as nd

_CROP = 48
_K = (128 - _CROP) // 2
_C = (_CROP - 1) / 2.0

_Y, _X = np.mgrid[0:_CROP, 0:_CROP].astype(float)
_DX = _X - _C
_DY = _Y - _C
_XS = _DX / 10.0
_YS = _DY / 10.0
_BASIS = np.stack(
    [np.ones_like(_XS), _XS, _YS], axis=-1
).reshape(-1, 3)

_R2 = _DX * _DX + _DY * _DY
_W0 = np.exp(-_R2 / (2.0 * 7.0 * 7.0)).reshape(-1)
_W0_SUM = float(_W0.sum())
_NPIX = _CROP * _CROP

_HANN = np.outer(np.hanning(_CROP), np.hanning(_CROP))
_INIT_W = _HANN * np.exp(
    -((_X - _C) ** 2 + (_Y - _C) ** 2) / (2.0 * 14.0 * 14.0)
)


def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    return P - nd.gaussian_filter(P, 6.0, mode='nearest')


def _peak3(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _xcorr_init(P, Q):
    a = P - P.mean()
    b = Q - Q.mean()
    a = a * _INIT_W
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 10
    mid = _CROP // 2
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    ox = _peak3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1]) if 0 < ix < 2 * R else 0.0
    oy = _peak3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix]) if 0 < iy < 2 * R else 0.0
    return float(ix - R + ox), float(iy - R + oy)


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    q = slice(24, 104)
    sc0 = np.sqrt(0.5 * (np.mean(PA[q, q] ** 2) + np.mean(PB[q, q] ** 2)))
    if not np.isfinite(sc0) or sc0 < 1e-10:
        return 0.0, 0.0
    PA /= sc0
    PB /= sc0

    PA = PA[_K:_K + _CROP, _K:_K + _CROP]
    PB = PB[_K:_K + _CROP, _K:_K + _CROP]

    u1, v1 = _xcorr_init(PA, PB)
    u2, v2 = _xcorr_init(PB, PA)
    u0 = float(np.clip(0.5 * (u1 - u2), -9.0, 9.0))
    v0 = float(np.clip(0.5 * (v1 - v2), -9.0, 9.0))

    # p = [u0, du/dx_scaled, du/dy_scaled, v0, dv/dx_scaled, dv/dy_scaled]
    p = np.zeros(6, float)
    p[0] = u0
    p[3] = v0

    stages = (
        (1.50, 6, 2.5),
        (0.80, 6, 2.2),
        (0.00, 6, 2.0),
    )

    for sig, iters, csig in stages:
        if sig > 0:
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
            U = p[0] + p[1] * _XS + p[2] * _YS
            V = p[3] + p[4] * _XS + p[5] * _YS

            ya = _Y - 0.5 * V
            xa = _X - 0.5 * U
            yb = _Y + 0.5 * V
            xb = _X + 0.5 * U

            av = nd.map_coordinates(
                Asf, [ya, xa], order=3, mode='nearest', prefilter=False
            )
            bv = nd.map_coordinates(
                Bsf, [yb, xb], order=3, mode='nearest', prefilter=False
            )

            gxa = nd.map_coordinates(gxA, [ya, xa], order=1, mode='nearest')
            gya = nd.map_coordinates(gyA, [ya, xa], order=1, mode='nearest')
            gxb = nd.map_coordinates(gxB, [yb, xb], order=1, mode='nearest')
            gyb = nd.map_coordinates(gyB, [yb, xb], order=1, mode='nearest')

            bx = (0.5 * (gxa + gxb)).reshape(-1)
            by = (0.5 * (gya + gyb)).reshape(-1)
            r = (bv - av).reshape(-1)

            rms = np.sqrt(float((_W0 * r * r).sum()) / _W0_SUM) + 1e-9
            wr = 1.0 / (1.0 + (r / (csig * rms)) ** 2)
            w = _W0 * wr
            ws = float(w.sum())
            if not np.isfinite(ws) or ws < 1e-12:
                break
            w /= ws

            J = np.empty((_NPIX, 6), float)
            J[:, :3] = _BASIS * bx[:, None]
            J[:, 3:] = _BASIS * by[:, None]

            H = J.T @ (J * w[:, None])
            g = J.T @ (w * r)

            base = float(np.trace(H)) / 6.0
            if not np.isfinite(base) or base < 1e-14:
                break
            reg = np.array(
                [2e-4, 2e-3, 2e-3, 2e-4, 2e-3, 2e-3], float
            ) * base
            H[np.diag_indices(6)] += reg

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            dp[[0, 3]] = np.clip(dp[[0, 3]], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp

            if np.abs(dp).sum() < 1e-4:
                break

    return float(p[0]), float(p[3])
