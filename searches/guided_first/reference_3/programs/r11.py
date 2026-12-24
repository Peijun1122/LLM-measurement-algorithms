import numpy as np
from scipy import ndimage as nd

# Crop coordinates are centred exactly between global pixels 63 and 64.
_Q = 80
_OFF = 24
_YY, _XX = np.mgrid[:_Q, :_Q].astype(float)
_CXL = (_Q - 1) / 2.0
_DX = _XX - _CXL
_DY = _YY - _CXL
_PX = _DX / 10.0
_PY = _DY / 10.0
_R2 = _DX * _DX + _DY * _DY
_N = _Q * _Q

_BASIS6 = np.stack(
    [np.ones_like(_PX), _PX, _PY,
     _PX * _PX, _PX * _PY, _PY * _PY], axis=-1
)
_BASIS6F = _BASIS6.reshape(_N, 6)
_MEAN_X2 = (10.0 * 10.0 - 1.0) / 12.0 / 100.0


def _par(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial_shift(A, B):
    q = 64
    k = 32
    a0 = A[k:k + q, k:k + q]
    b0 = B[k:k + q, k:k + q]
    yy, xx = np.mgrid[:q, :q].astype(float)
    c = (q - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 9.0 ** 2))
    a = (a0 - (a0 * w).sum() / (w.sum() + 1e-12)) * w
    b = b0 - b0.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 10
    cc = q // 2
    S = corr[cc - R:cc + R + 1, cc - R:cc + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = int(np.clip(i, 1, 2 * R - 1))
    j = int(np.clip(j, 1, 2 * R - 1))
    du = (j - R) + _par(S[i, j - 1], S[i, j], S[i, j + 1])
    dv = (i - R) + _par(S[i - 1, j], S[i, j], S[i + 1, j])
    return float(du), float(dv)


def _density(A):
    """Approximate tracer density in particles per 100 pixels."""
    Ac = A[_OFF:_OFF + _Q, _OFF:_OFF + _Q]
    S = nd.gaussian_filter(Ac, 0.85, mode='nearest')
    D = S - nd.gaussian_filter(Ac, 2.7, mode='nearest')
    med = float(np.median(D))
    below = D[D < med]
    if below.size > 40:
        sig = float(np.median(med - below) / 0.67448975)
    else:
        sig = float(np.std(D))
    sig = max(sig, 1e-7)

    mx = nd.maximum_filter(D, size=3, mode='nearest')
    mask = (D > med + 3.2 * sig) & (D >= mx)
    mask &= (_R2 < 35.0 * 35.0)
    count = int(mask.sum())

    area_units = np.pi * 35.0 * 35.0 / 100.0
    dens = float(count) / area_units
    if count < 3:
        dens = 0.40
    return float(np.clip(dens, 0.40, 18.0))


def _solve(H, rhs):
    tr = float(np.trace(H)) + 1e-12
    H = H + np.eye(H.shape[0]) * (2.0e-4 * tr + 1e-12)
    try:
        return np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(H, rhs, rcond=None)[0]


def _global_fit(A, B, dens):
    Ac = A[_OFF:_OFF + _Q, _OFF:_OFF + _Q]
    Bc = B[_OFF:_OFF + _Q, _OFF:_OFF + _Q]

    p = np.zeros(12, float)
    u0, v0 = _initial_shift(A, B)
    p[0], p[6] = u0, v0

    quadratic = dens >= 2.8
    sw = 8.5 if quadratic else 10.5
    if quadratic:
        stages = ((1.35, 3), (0.75, 3), (0.0, 3))
    else:
        stages = ((1.35, 3), (0.75, 3), (0.0, 3))

    w0 = np.exp(-_R2 / (2.0 * sw * sw)).ravel()

    for istage, (sigma, iters) in enumerate(stages):
        if sigma > 0.0:
            a = nd.gaussian_filter(Ac, sigma, mode='nearest')
            b = nd.gaussian_filter(Bc, sigma, mode='nearest')
        else:
            a = Ac
            b = Bc

        ay, ax = np.gradient(a)
        bsp = nd.spline_filter(b, order=3, mode='nearest')
        use_quad = quadratic and istage > 0

        for _ in range(iters):
            U = (p[0] + p[1] * _PX + p[2] * _PY +
                 p[3] * _PX * _PX + p[4] * _PX * _PY + p[5] * _PY * _PY)
            V = (p[6] + p[7] * _PX + p[8] * _PY +
                 p[9] * _PX * _PX + p[10] * _PX * _PY + p[11] * _PY * _PY)

            yy = _YY + V
            xx = _XX + U
            bw = nd.map_coordinates(
                bsp, [yy, xx], order=3, mode='nearest', prefilter=False
            )
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            inside = ((yy >= 0.0) & (yy <= _Q - 1.0) &
                      (xx >= 0.0) & (xx <= _Q - 1.0)).ravel()
            wi = w0 * inside
            den = float(wi.sum()) + 1e-12
            sc = float(np.sqrt((wi * r.ravel() ** 2).sum() / den)) + 1e-9
            w = wi / (1.0 + (r.ravel() / (2.0 * sc)) ** 2)

            if use_quad:
                D = _BASIS6F
                K = 6
                idx = np.arange(12)
            else:
                D = _BASIS6F[:, :3]
                K = 3
                idx = np.array([0, 1, 2, 6, 7, 8])

            gxf = gx.ravel()
            gyf = gy.ravel()
            rf = r.ravel()
            J = np.concatenate([gxf[:, None] * D, gyf[:, None] * D], axis=1)
            H = J.T @ (J * w[:, None])
            rhs = J.T @ (w * rf)
            dp = -_solve(H, rhs)

            for k, jj in enumerate(idx):
                val = float(dp[k])
                if jj in (0, 6):
                    val = float(np.clip(val, -1.0, 1.0))
                else:
                    val = float(np.clip(val, -0.5, 0.5))
                p[jj] += val

            if abs(float(dp[0])) + abs(float(dp[K])) < 1.5e-3:
                break

    u = p[0] + (p[3] + p[5]) * _MEAN_X2
    v = p[6] + (p[9] + p[11]) * _MEAN_X2
    return p, float(u), float(v), quadratic


def _central_basis_mean(L, K):
    offs = np.arange(-4.5, 5.5, 1.0)
    ox, oy = np.meshgrid(offs, offs)
    r2 = ox * ox + oy * oy
    g = np.exp(-r2 / (2.0 * L * L))
    cols = [g]
    if K >= 3:
        cols.extend([g * ox / L, g * oy / L])
    if K >= 6:
        zx = ox / L
        zy = oy / L
        cols.extend([g * zx * zx, g * zx * zy, g * zy * zy])
    M = np.stack(cols, axis=-1).reshape(-1, K)
    return M.mean(axis=0)


def _local_correction(Ac, Bc, p, dens):
    U0 = (p[0] + p[1] * _PX + p[2] * _PY +
          p[3] * _PX * _PX + p[4] * _PX * _PY + p[5] * _PY * _PY)
    V0 = (p[6] + p[7] * _PX + p[8] * _PY +
          p[9] * _PX * _PX + p[10] * _PX * _PY + p[11] * _PY * _PY)

    L = float(np.clip(np.sqrt(150.0 / max(dens, 0.4)), 10.0, 22.0))
    ne = dens * 2.0 * np.pi * L * L / 100.0
    if ne >= 12.0:
        K = 6
    elif ne >= 4.0:
        K = 3
    else:
        K = 1

    g = np.exp(-_R2 / (2.0 * L * L))
    zx = _DX / L
    zy = _DY / L
    cols = [g]
    if K >= 3:
        cols.extend([g * zx, g * zy])
    if K >= 6:
        cols.extend([g * zx * zx, g * zx * zy, g * zy * zy])
    D = np.stack(cols, axis=-1).reshape(_N, K)
    m = _central_basis_mean(L, K)

    q = np.zeros(2 * K, float)
    ws = np.exp(-_R2 / (2.0 * (1.75 * L) ** 2)).ravel()

    rrel = min(1.5, 0.05 + 0.5 / max(ne, 0.5))

    stages = ((1.0, 3), (0.5, 2), (0.0, 3))
    for sigma, iters in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(Ac, sigma, mode='nearest')
            b = nd.gaussian_filter(Bc, sigma, mode='nearest')
        else:
            a = Ac
            b = Bc

        ay, ax = np.gradient(a)
        bsp = nd.spline_filter(b, order=3, mode='nearest')

        for _ in range(iters):
            du = (D @ q[:K]).reshape(_Q, _Q)
            dv = (D @ q[K:]).reshape(_Q, _Q)
            yy = _YY + V0 + dv
            xx = _XX + U0 + du

            bw = nd.map_coordinates(
                bsp, [yy, xx], order=3, mode='nearest', prefilter=False
            )
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            inside = ((yy >= 0.0) & (yy <= _Q - 1.0) &
                      (xx >= 0.0) & (xx <= _Q - 1.0)).ravel()
            wi = ws * inside
            den = float(wi.sum()) + 1e-12
            sc = float(np.sqrt((wi * r.ravel() ** 2).sum() / den)) + 1e-9
            w = wi / (1.0 + (r.ravel() / (2.0 * sc)) ** 2)

            gxf = gx.ravel()
            gyf = gy.ravel()
            rf = r.ravel()
            J = np.concatenate([gxf[:, None] * D, gyf[:, None] * D], axis=1)
            H = J.T @ (J * w[:, None])
            rhs = J.T @ (w * rf)

            trh = float(np.trace(H)) + 1e-12
            lam = (rrel / (2.0 * K)) * trh + 1e-12
            H = H + np.eye(2 * K) * lam
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]

            dp = np.clip(dp, -0.45, 0.45)
            q += dp
            if float(np.max(np.abs(dp))) < 1.5e-3:
                break

    cu = float(m @ q[:K])
    cv = float(m @ q[K:])
    return cu, cv, float(ne), K


def estimate(A, B, G):
    A0 = np.asarray(A, float) - np.asarray(G, float)
    B0 = np.asarray(B, float) - np.asarray(G, float)
    A0 -= float(np.median(A0))
    B0 -= float(np.median(B0))

    dens = _density(A0)
    p, u_base, v_base, quadratic = _global_fit(A0, B0, dens)

    Ac = A0[_OFF:_OFF + _Q, _OFF:_OFF + _Q]
    Bc = B0[_OFF:_OFF + _Q, _OFF:_OFF + _Q]
    cu, cv, ne, K = _local_correction(Ac, Bc, p, dens)

    alpha = float(np.clip((ne - 1.2) / 4.5, 0.0, 1.0))
    mag = abs(cu) + abs(cv)
    if ne < 6.0 and mag > 1.0:
        alpha *= max(0.30, 1.0 - (mag - 1.0) / 2.0)
    if not quadratic and ne < 3.0:
        alpha *= 0.7

    return float(u_base + alpha * cu), float(v_base + alpha * cv)
