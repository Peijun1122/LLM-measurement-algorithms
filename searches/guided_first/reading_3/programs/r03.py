import numpy as np
from scipy import ndimage as nd

# Fixed geometry around the centre (63.5, 63.5)
_N = 128
_SLICE = slice(32, 96)
_Y0, _X0 = np.mgrid[32:96, 32:96].astype(float)
_DX = _X0 - 63.5
_DY = _Y0 - 63.5
_S = 11.0
_XS = _DX / _S
_YS = _DY / _S
_BASIS = np.stack(
    [np.ones_like(_XS), _XS, _YS, _XS * _XS, _XS * _YS, _YS * _YS],
    axis=-1,
).reshape(-1, 6)
_SIGW = 11.0
_W0 = np.exp(-(_DX * _DX + _DY * _DY) / (2.0 * _SIGW * _SIGW)).reshape(-1)
_SHAPE = (64, 64)
_NPIX = 64 * 64

_HANN = np.outer(np.hanning(64), np.hanning(64))
_yy, _xx = np.mgrid[:64, :64].astype(float)
_INIT_W = _HANN * np.exp(-((_xx - 31.5) ** 2 + (_yy - 31.5) ** 2) / (2.0 * 14.0 * 14.0))


def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    P = P - nd.gaussian_filter(P, 5.0, mode='nearest')
    return P


def _peak3(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _xcorr_init(P, Q):
    a = P[_SLICE, _SLICE].copy()
    b = Q[_SLICE, _SLICE].copy()
    a = (a - a.mean()) * _INIT_W
    b = b - b.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 10
    mid = 32
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    ox = _peak3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1]) if 0 < ix < 2 * R else 0.0
    oy = _peak3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix]) if 0 < iy < 2 * R else 0.0
    return float(ix - R + ox), float(iy - R + oy)


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    # Common intensity normalisation (symmetric in A,B)
    q = slice(24, 104)
    sc0 = np.sqrt(0.5 * (np.mean(PA[q, q] ** 2) + np.mean(PB[q, q] ** 2)))
    if not np.isfinite(sc0) or sc0 < 1e-10:
        return 0.0, 0.0
    PA = PA / sc0
    PB = PB / sc0

    # Exchange-symmetric coarse initialisation
    u1, v1 = _xcorr_init(PA, PB)
    u2, v2 = _xcorr_init(PB, PA)
    u0 = float(np.clip(0.5 * (u1 - u2), -9.0, 9.0))
    v0 = float(np.clip(0.5 * (v1 - v2), -9.0, 9.0))

    # p = [u0,u_x,u_y,u_xx,u_xy,u_yy, v0,v_x,v_y,v_xx,v_xy,v_yy]
    p = np.zeros(12, float)
    p[0] = u0
    p[6] = v0

    stages = (
        (1.20, 6, 5.0, 0.20),
        (0.60, 6, 3.5, 0.06),
        (0.25, 6, 2.6, 0.02),
    )

    for sig, iters, c_rob, qreg in stages:
        As = nd.gaussian_filter(PA, sig, mode='nearest')
        Bs = nd.gaussian_filter(PB, sig, mode='nearest')
        gyA, gxA = np.gradient(As)
        gyB, gxB = np.gradient(Bs)

        # Prefilter once per stage for cubic interpolation
        Asf = nd.spline_filter(As, order=3, mode='nearest')
        Bsf = nd.spline_filter(Bs, order=3, mode='nearest')

        for _ in range(iters):
            U = (_BASIS @ p[:6]).reshape(_SHAPE)
            V = (_BASIS @ p[6:]).reshape(_SHAPE)

            ya = _Y0 - 0.5 * V
            xa = _X0 - 0.5 * U
            yb = _Y0 + 0.5 * V
            xb = _X0 + 0.5 * U

            av = nd.map_coordinates(
                Asf, [ya, xa], order=3, mode='nearest', prefilter=False
            )
            bv = nd.map_coordinates(
                Bsf, [yb, xb], order=3, mode='nearest', prefilter=False
            )

            gxa_s = nd.map_coordinates(gxA, [ya, xa], order=1, mode='nearest')
            gya_s = nd.map_coordinates(gyA, [ya, xa], order=1, mode='nearest')
            gxb_s = nd.map_coordinates(gxB, [yb, xb], order=1, mode='nearest')
            gyb_s = nd.map_coordinates(gyB, [yb, xb], order=1, mode='nearest')

            bx = 0.5 * (gxa_s + gxb_s)
            by = 0.5 * (gya_s + gyb_s)
            r = (bv - av).reshape(-1)

            # Residual scale inside the central weighting window
            rms = np.sqrt(np.sum(_W0 * r * r) / (np.sum(_W0) + 1e-12)) + 1e-9
            wr = 1.0 / (1.0 + (r / (c_rob * rms)) ** 2)
            w = _W0 * wr
            ws = np.sum(w)
            if not np.isfinite(ws) or ws < 1e-12:
                break
            w /= ws

            J = np.empty((_NPIX, 12), float)
            J[:, :6] = _BASIS * bx.reshape(-1)[:, None]
            J[:, 6:] = _BASIS * by.reshape(-1)[:, None]

            H = J.T @ (J * w[:, None])
            g = J.T @ (w * r)

            base = max(float(np.median(np.diag(H))), 1e-12)
            reg = np.array(
                [1e-3, 2e-3, 2e-3, qreg, qreg, qreg] * 2, float
            ) * base
            H[np.diag_indices(12)] += reg

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            lim = np.array([0.9, 0.40, 0.40, 0.30, 0.30, 0.30] * 2, float)
            dp = np.clip(dp, -lim, lim)
            p += dp

            if np.linalg.norm(dp[:6]) + np.linalg.norm(dp[6:]) < 1e-5:
                break

    # Mean of the midpoint displacement model over the central 10x10 pixels
    var = 8.25 / (_S * _S)
    u = p[0] + (p[3] + p[5]) * var
    v = p[6] + (p[9] + p[11]) * var
    return float(u), float(v)
