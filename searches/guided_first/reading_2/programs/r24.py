import numpy as np
from scipy import ndimage as nd

_N = 64
_C = (_N - 1) * 0.5

_Y, _X = np.mgrid[:_N, :_N].astype(float)
_DX = _X - _C
_DY = _Y - _C
_XS = (_DX / 10.0).ravel()
_YS = (_DY / 10.0).ravel()
_XF = _X.ravel()
_YF = _Y.ravel()
_R2 = (_DX ** 2 + _DY ** 2).ravel()
_WCORR = np.exp(-(_DX ** 2 + _DY ** 2) / (2.0 * 8.5 * 8.5))
_ONES = np.ones(_N * _N)

_B6 = np.column_stack((
    _ONES, _XS, _YS,
    _XS * _XS, _XS * _YS, _YS * _YS
))

_X3 = 0.25 * _XS * _XS * _XS
_X2Y = 0.25 * _XS * _XS * _YS
_XY2 = 0.25 * _XS * _YS * _YS
_Y3 = 0.25 * _YS * _YS * _YS

_B10 = np.column_stack((
    _ONES, _XS, _YS,
    _XS * _XS, _XS * _YS, _YS * _YS,
    _X3, _X2Y, _XY2, _Y3
))

_REG6 = np.array([1.0, 1.0, 1.0, 3.0, 3.0, 3.0], dtype=float)
_REG10 = np.array(
    [1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 16.0, 16.0, 16.0, 16.0],
    dtype=float
)


def _parabola(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _particle_weight(F, G):
    d = F - G
    fine = nd.gaussian_filter(d, 0.65, mode='nearest')
    broad = nd.gaussian_filter(d, 2.30, mode='nearest')
    h = fine - broad
    med = float(np.median(h))
    mad = 1.4826 * float(np.median(np.abs(h - med))) + 1e-9
    z = (h - med) / mad
    pos = np.clip(z - 1.15, 0.0, 8.0)
    e = nd.gaussian_filter(pos, 1.05, mode='nearest')
    return np.clip(e / 1.25, 0.0, 1.0).astype(float)


def _init_shift(a, b, wa, wb):
    ka = 0.18 + 0.82 * wa
    kb = 0.18 + 0.82 * wb
    aw = (a - float(a.mean())) * _WCORR * ka
    bw = (b - float(b.mean())) * kb
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real
    )
    mid = _N // 2
    R = 10
    sub = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _parabola(sub[j, i - 1], sub[j, i], sub[j, i + 1])
    v = (j - R) + _parabola(sub[j - 1, i], sub[j, i], sub[j + 1, i])
    return float(u), float(v)


def _lk_quad(a0, b0, wa0, wb0):
    wa = np.clip(wa0.ravel(), 0.0, 1.0)
    wb_raw = np.clip(wb0.ravel(), 0.0, 1.0)
    floor = 0.12

    u0, v0 = _init_shift(a0, b0, wa0, wb0)
    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    # Five-parameter-per-component stages, then exactly converged quadratic
    # sharp stage, then a short regularized cubic refinement.
    stages = (
        (1.5, 4, 7.5, False),
        (0.9, 4, 8.5, False),
        (0.0, 3, 9.0, False),
        (0.0, 4, 9.0, True),
    )

    K = 6
    Bmat = _B6
    reg_diag = _REG6
    sc = 0.0
    sc_quad = 0.0
    uq = vq = 0.0

    for sigma, iterations, sigma_w, use_cubic in stages:
        if use_cubic:
            q = 0.0825
            uq = float(p[0] + q * (p[3] + p[5]))
            vq = float(p[6] + q * (p[9] + p[11]))
            sc_quad = float(sc)

            p10 = np.zeros(20, dtype=float)
            p10[:6] = p[:6]
            p10[10:16] = p[6:12]
            p = p10
            K = 10
            Bmat = _B10
            reg_diag = _REG10

        if sigma > 0.0:
            a = nd.gaussian_filter(a0, sigma, mode='nearest')
            b = nd.gaussian_filter(b0, sigma, mode='nearest')
        else:
            a = a0
            b = b0

        bspline = nd.spline_filter(b, order=3, mode='nearest')
        ay, ax = np.gradient(a)
        axf = ax.ravel()
        ayf = ay.ravel()
        af = a.ravel()

        w0 = np.exp(-_R2 / (2.0 * sigma_w * sigma_w))

        for _ in range(iterations):
            u = Bmat @ p[:K]
            v = Bmat @ p[K:2 * K]
            xx = _XF + u
            yy = _YF + v
            inside = (
                (xx >= 0.0) & (xx <= _N - 1.0) &
                (yy >= 0.0) & (yy <= _N - 1.0)
            )

            bw = nd.map_coordinates(
                bspline, [yy, xx], order=3, prefilter=False, mode='nearest'
            )
            res = bw - af

            bw2 = bw.reshape(_N, _N)
            by, bx = np.gradient(bw2)
            gx = 0.5 * (axf + bx.ravel())
            gy = 0.5 * (ayf + by.ravel())

            wbw = nd.map_coordinates(
                wb_raw, [yy, xx], order=1, prefilter=False, mode='nearest'
            ).ravel()
            feature_w = 0.5 * (wa + np.clip(wbw, 0.0, 1.0))
            kernel_w = floor + (1.0 - floor) * np.clip(feature_w, 0.0, 1.0)

            active = w0 * inside * kernel_w
            denom = float(active.sum()) + 1e-12
            sc = np.sqrt(float((active * res * res).sum()) / denom) + 1e-9
            w = active / (1.0 + (res / (2.0 * sc)) ** 2)

            wgx = w * gx
            wgy = w * gy

            Huu = Bmat.T @ (Bmat * (wgx * gx)[:, None])
            Huv = Bmat.T @ (Bmat * (wgx * gy)[:, None])
            Hvv = Bmat.T @ (Bmat * (wgy * gy)[:, None])

            H = np.empty((2 * K, 2 * K), dtype=float)
            H[:K, :K] = Huu
            H[:K, K:] = Huv
            H[K:, :K] = Huv.T
            H[K:, K:] = Hvv

            gvec = np.empty(2 * K, dtype=float)
            gvec[:K] = Bmat.T @ (wgx * res)
            gvec[K:] = Bmat.T @ (wgy * res)

            tr = float(np.trace(H)) + 1e-12
            H += np.diag(1e-4 * tr * np.concatenate((reg_diag, reg_diag)) + 1e-8)

            try:
                dp = -np.linalg.solve(H, gvec)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, gvec, rcond=None)[0]

            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[K] = np.clip(dp[K], -1.0, 1.0)
            for k in (1, 2, K + 1, K + 2):
                dp[k] = np.clip(dp[k], -0.5, 0.5)
            for k in (3, 4, 5, K + 3, K + 4, K + 5):
                dp[k] = np.clip(dp[k], -0.25, 0.25)
            if K == 10:
                for k in range(6, 10):
                    dp[k] = np.clip(dp[k], -0.12, 0.12)
                    dp[K + k] = np.clip(dp[K + k], -0.12, 0.12)

            p += dp
            p[0] = float(np.clip(p[0], -12.0, 12.0))
            p[K] = float(np.clip(p[K], -12.0, 12.0))

            if abs(dp[0]) + abs(dp[K]) < 1e-3 and float(np.linalg.norm(dp)) < 0.02:
                break

    q = 0.0825
    uc = float(p[0] + q * (p[3] + p[5]))
    vc = float(p[10] + q * (p[13] + p[15]))
    sc_cubic = float(sc)

    du = uc - uq
    dv = vc - vq
    mag = float(np.hypot(du, dv))

    # Trust the cubic correction mainly when it is large enough to matter,
    # and additionally when it measurably improves the robust residual.
    mag_gate = float(np.clip((mag - 0.006) / 0.018, 0.0, 1.0))
    if sc_quad > 1e-9:
        improve = (sc_quad - sc_cubic) / sc_quad
    else:
        improve = 0.0
    residual_gate = float(np.clip(0.5 + 50.0 * improve, 0.5, 1.0))

    gamma = 0.30 + 0.70 * mag_gate * residual_gate

    u_mean = uq + gamma * du
    v_mean = vq + gamma * dv
    return float(u_mean), float(v_mean)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    k = (A.shape[0] - _N) // 2
    sl = slice(k, k + _N)
    a = A[sl, sl]
    b = B[sl, sl]
    g = G[sl, sl]

    wa = _particle_weight(a, g)
    wb = _particle_weight(b, g)

    uf, vf = _lk_quad(a, b, wa, wb)
    ub, vb = _lk_quad(b, a, wb, wa)

    u = 0.5 * (uf - ub)
    v = 0.5 * (vf - vb)
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))
