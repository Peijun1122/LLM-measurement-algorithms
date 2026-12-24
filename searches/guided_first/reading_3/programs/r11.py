import numpy as np
from scipy import ndimage as nd

_CROP = 48
_K = (128 - _CROP) // 2
_CENTER = 63.5
_SPACING = 11.5
_NP = _CROP * _CROP

# 5 x 5 bilinear control net covering the crop.
def _make_basis(Y, X):
    vy = np.asarray(Y, float).ravel()
    vx = np.asarray(X, float).ravel()
    gy = np.clip((vy - _CENTER) / _SPACING + 2.0, 0.0, 3.999999)
    gx = np.clip((vx - _CENTER) / _SPACING + 2.0, 0.0, 3.999999)
    iy = np.floor(gy).astype(int)
    ix = np.floor(gx).astype(int)
    sy = gy - iy
    sx = gx - ix
    rows = np.arange(vy.size)
    B = np.zeros((vy.size, 25), float)
    B[rows, iy * 5 + ix] += (1.0 - sy) * (1.0 - sx)
    B[rows, iy * 5 + ix + 1] += (1.0 - sy) * sx
    B[rows, (iy + 1) * 5 + ix] += sy * (1.0 - sx)
    B[rows, (iy + 1) * 5 + ix + 1] += sy * sx
    return B

_YG, _XG = np.mgrid[_K:_K + _CROP, _K:_K + _CROP].astype(float)
_YL, _XL = (_YG - _K).ravel(), (_XG - _K).ravel()
_BASIS = _make_basis(_YG, _XG)

_CY, _CX = np.mgrid[59:69, 59:69].astype(float)
_CBASIS = _make_basis(_CY, _CX).mean(axis=0)

_DX = (_XG - _CENTER).ravel()
_DY = (_YG - _CENTER).ravel()
_R2 = _DX * _DX + _DY * _DY

# Smoothness regularizers on the 5x5 control net.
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
    return P - nd.gaussian_filter(P, 5.5, mode="nearest")


def _parabola(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _peak(S, R):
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


def _initial_shift(PA, PB):
    a0 = PA[_K:_K + _CROP, _K:_K + _CROP]
    b0 = PB[_K:_K + _CROP, _K:_K + _CROP]
    yy, xx = np.mgrid[:_CROP, :_CROP].astype(float)
    c = (_CROP - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 15.0 * 15.0))
    sw = float(w.sum()) + 1e-12
    swr = np.sqrt(w)
    a = (a0 - float((a0 * w).sum()) / sw) * swr
    b = (b0 - float((b0 * w).sum()) / sw) * swr
    na = float(np.sqrt((a * a).sum())) + 1e-12
    nb = float(np.sqrt((b * b).sum())) + 1e-12
    a /= na
    b /= nb

    N = 128
    o = (N - _CROP) // 2
    ap = np.zeros((N, N), float)
    bp = np.zeros((N, N), float)
    ap[o:o + _CROP, o:o + _CROP] = a
    bp[o:o + _CROP, o:o + _CROP] = b
    C = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(ap)) * np.fft.rfft2(bp), s=(N, N))
    )
    R = 11
    m = N // 2
    S = C[m - R:m + R + 1, m - R:m + R + 1]
    u, v, q = _peak(S, R)
    if q < 0.35 or not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))


def _density(PA, PB):
    # Robust local-maxima particle count in particles per 100 pixels.
    def one(P):
        a = P[_K:_K + _CROP, _K:_K + _CROP]
        D = nd.gaussian_filter(a, 0.65, mode="nearest") - nd.gaussian_filter(a, 2.1, mode="nearest")
        med = float(np.median(D))
        mad = float(np.median(np.abs(D - med)))
        sd = 1.4826 * mad
        if not np.isfinite(sd) or sd < 1e-8:
            return 0.0
        mx = nd.maximum_filter(D, size=3, mode="nearest")
        cnt = int(np.sum((D == mx) & (D > med + 3.1 * sd) & (D > 0.0)))
        return 100.0 * cnt / float(_CROP * _CROP)
    return 0.5 * (one(PA) + one(PB))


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

    PA = PA[_K:_K + _CROP, _K:_K + _CROP]
    PB = PB[_K:_K + _CROP, _K:_K + _CROP]

    dens = float(np.clip(_density(PA, PB), 0.0, 20.0))
    sigw = float(np.clip(12.4 - 0.25 * dens, 9.0, 12.2))
    W0 = np.exp(-_R2 / (2.0 * sigw * sigw))
    W0S = float(W0.sum()) + 1e-12

    u0, v0 = _initial_shift(PA, PB)
    p = np.zeros(50, float)
    p[:25] = u0
    p[25:] = v0

    stages = (
        (1.40, 4, 0.052, 2.60, 1.00),
        (0.70, 4, 0.025, 2.25, 1.00),
        (0.00, 5, 0.013, 1.85, 0.75),
    )

    for sig, iters, lam2, csig, clipv in stages:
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

            ya = _YL - 0.5 * V
            xa = _XL - 0.5 * U
            yb = _YL + 0.5 * V
            xb = _XL + 0.5 * U

            av = nd.map_coordinates(Asf, [ya, xa], order=3, mode="nearest", prefilter=False)
            bv = nd.map_coordinates(Bsf, [yb, xb], order=3, mode="nearest", prefilter=False)

            gxa = nd.map_coordinates(gxA, [ya, xa], order=1, mode="nearest")
            gya = nd.map_coordinates(gyA, [ya, xa], order=1, mode="nearest")
            gxb = nd.map_coordinates(gxB, [yb, xb], order=1, mode="nearest")
            gyb = nd.map_coordinates(gyB, [yb, xb], order=1, mode="nearest")

            ins = (
                (ya >= 0.0) & (ya <= _CROP - 1.0) &
                (xa >= 0.0) & (xa <= _CROP - 1.0) &
                (yb >= 0.0) & (yb <= _CROP - 1.0) &
                (xb >= 0.0) & (xb <= _CROP - 1.0)
            ).ravel().astype(float)
            wb = W0 * ins
            swb = float(wb.sum())
            if not np.isfinite(swb) or swb < 1e-12:
                break

            # First z-score with the base central weights.
            ma = float((wb * av).sum()) / swb
            mb = float((wb * bv).sum()) / swb
            sa = np.sqrt(max(float((wb * (av - ma) ** 2).sum()) / swb, 0.0))
            sb = np.sqrt(max(float((wb * (bv - mb) ** 2).sum()) / swb, 0.0))
            if sa < 1e-7 or sb < 1e-7:
                break
            r0 = (bv - mb) / sb - (av - ma) / sa
            rms = np.sqrt(float((wb * r0 * r0).sum()) / swb) + 1e-7
            rob = 1.0 / (1.0 + (r0 / (csig * rms)) ** 2)
            w = wb * rob
            sw = float(w.sum())
            if not np.isfinite(sw) or sw < 1e-12:
                break
            w /= sw

            # Recompute symmetric z-scores under the robust weights.
            ma = float((w * av).sum())
            mb = float((w * bv).sum())
            sa = np.sqrt(max(float((w * (av - ma) ** 2).sum()), 0.0))
            sb = np.sqrt(max(float((w * (bv - mb) ** 2).sum()), 0.0))
            if sa < 1e-7 or sb < 1e-7:
                break
            r = (bv - mb) / sb - (av - ma) / sa

            gx = 0.5 * (gxa / sa + gxb / sb)
            gy = 0.5 * (gya / sa + gyb / sb)

            Bmat = _BASIS
            Huu = Bmat.T @ (Bmat * (w * gx * gx)[:, None])
            Huv = Bmat.T @ (Bmat * (w * gx * gy)[:, None])
            Hvv = Bmat.T @ (Bmat * (w * gy * gy)[:, None])
            ru = Bmat.T @ (w * gx * r)
            rv = Bmat.T @ (w * gy * r)

            base = (float(np.trace(Huu)) + float(np.trace(Hvv))) / 50.0
            if not np.isfinite(base) or base < 1e-14:
                break

            regmat = base * (0.002 * _R1 + lam2 * _R2M)
            regmat[np.diag_indices(25)] += base * 1e-5

            H50 = np.empty((50, 50), float)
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
    if (not np.isfinite(u_out) or not np.isfinite(v_out) or
            abs(u_out - u0) > 5.0 or abs(v_out - v0) > 5.0):
        u_out, v_out = u0, v0
    return float(np.clip(u_out, -11.0, 11.0)), float(np.clip(v_out, -11.0, 11.0))
