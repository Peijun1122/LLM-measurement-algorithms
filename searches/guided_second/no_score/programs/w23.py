import numpy as np
from scipy import ndimage as nd

_N = 128
_C = 63.5
_Y, _X = np.mgrid[:_N, :_N].astype(float)
_WIN_CACHE = {}

_g = np.array([(x, y) for y in (-1, 0, 1) for x in (-1, 0, 1)], float)
_BASIS = np.column_stack([np.ones(9), _g[:, 0], _g[:, 1],
                          _g[:, 0] ** 2, _g[:, 0] * _g[:, 1], _g[:, 1] ** 2])
_PINV = np.linalg.pinv(_BASIS)


def _get_window(L, sig):
    key = (L, round(float(sig), 3))
    if key in _WIN_CACHE:
        return _WIN_CACHE[key]
    yy, xx = np.mgrid[:L, :L].astype(float)
    xx -= (L - 1) / 2.0
    yy -= (L - 1) / 2.0
    W = np.exp(-(xx * xx + yy * yy) / (2.0 * sig * sig))
    half = (L - 1) / 2.0
    d = np.minimum(np.minimum(xx + half, half - xx),
                   np.minimum(yy + half, half - yy))
    t = min(5.0, 0.16 * L)
    q = np.clip(d / max(t, 1e-6), 0.0, 1.0)
    q = q * q * (3.0 - 2.0 * q)
    W *= q
    sw = np.sqrt(W)
    out = (W, sw, float(W.sum() + 1e-12))
    _WIN_CACHE[key] = out
    return out


def _peak_fit(S, j, i):
    v = S[j - 1:j + 2, i - 1:i + 2]
    dx = dy = 0.0
    ok = False
    try:
        vv = v - float(S.min()) + 1e-9
        if np.all(vv > 0):
            co = _PINV @ np.log(vv).ravel()
            qxx, qxy, qyy = co[3], co[4], co[5]
            det = qxx * qyy - 0.25 * qxy * qxy
            if qxx < 0.0 and det > 1e-12:
                H = np.array([[2.0 * qxx, qxy],
                              [qxy, 2.0 * qyy]], float)
                off = np.linalg.solve(H, -np.array([co[1], co[2]], float))
                if np.all(np.isfinite(off)) and np.max(np.abs(off)) < 1.2:
                    dx, dy = float(off[0]), float(off[1])
                    ok = True
    except Exception:
        ok = False

    if not ok:
        def par(a, b, c):
            den = a - 2.0 * b + c
            if den < -1e-12:
                return float(np.clip(0.5 * (a - c) / den, -0.7, 0.7))
            return 0.0
        dx = par(S[j, i - 1], S[j, i], S[j, i + 1])
        dy = par(S[j - 1, i], S[j, i], S[j + 1, i])

    dx = float(np.clip(dx, -0.7, 0.7))
    dy = float(np.clip(dy, -0.7, 0.7))
    return dx, dy


def _corr(A, B, xc, yc, L, sig, R):
    ay = int(round(yc - L / 2.0 + 0.5))
    ax = int(round(xc - L / 2.0 + 0.5))
    if ay < 0 or ax < 0 or ay + L > A.shape[0] or ax + L > A.shape[1]:
        return 0.0, 0.0, 0.0, 0.0

    Ap = A[ay:ay + L, ax:ax + L]
    Bp = B[ay:ay + L, ax:ax + L]
    W, sw, Wsum = _get_window(L, sig)

    ma = np.sum(W * Ap) / Wsum
    mb = np.sum(W * Bp) / Wsum
    a = (Ap - ma) * sw
    b = (Bp - mb) * sw

    na = np.sqrt(np.sum(a * a)) + 1e-12
    nb = np.sqrt(np.sum(b * b)) + 1e-12
    if na < 1e-9 or nb < 1e-9:
        return 0.0, 0.0, 0.0, 0.0
    a /= na
    b /= nb

    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    C = np.fft.irfft2(np.conj(fa) * fb, s=(L, L))
    S = np.fft.fftshift(C)

    c = L // 2
    sub = S[c - R:c + R + 1, c - R:c + R + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j = c - R + jj
    i = c - R + ii
    peak = float(S[j, i])

    std = float(S.std()) + 1e-12
    z = (peak - float(S.mean())) / std
    q = peak

    sx, sy = _peak_fit(S, j, i)
    du = float(i - c) + sx
    dv = float(j - c) + sy
    return du, dv, q, z


def _fill(Grid, mask, sig):
    n0, n1 = Grid.shape
    if mask.all():
        return Grid.copy()
    valid = np.argwhere(mask)
    if valid.size == 0:
        return np.zeros_like(Grid)
    out = Grid.copy()
    inv = np.argwhere(~mask)
    vals = Grid[valid[:, 0], valid[:, 1]]
    inv_s2 = 1.0 / (2.0 * sig * sig)
    for j, i in inv:
        d2 = (valid[:, 0] - j) ** 2 + (valid[:, 1] - i) ** 2
        w = np.exp(-d2.astype(float) * inv_s2)
        sw = float(w.sum())
        if sw > 1e-12:
            out[j, i] = float(np.sum(w * vals) / sw)
        else:
            out[j, i] = 0.0
    return out


def _eval_grid(U, x0, y0, dx, dy, xs, ys, order=1):
    GY, GX = np.meshgrid((np.asarray(ys, float) - y0) / dy,
                         (np.asarray(xs, float) - x0) / dx,
                         indexing='ij')
    return nd.map_coordinates(U, [GY, GX], order=order, mode='nearest')


def _warp(Bspl, U, V, x0, y0, dx, dy, order=3):
    gy = (_Y - y0) / dy
    gx = (_X - x0) / dx
    u = nd.map_coordinates(U, [gy, gx], order=order, mode='nearest')
    v = nd.map_coordinates(V, [gy, gx], order=order, mode='nearest')
    return nd.map_coordinates(Bspl, [_Y + v, _X + u], order=3,
                              prefilter=False, mode='nearest')


def _average_centre(U, V, x0, y0, dx, dy):
    coords = np.arange(59, 69, dtype=float)
    GY, GX = np.meshgrid((coords - y0) / dy, (coords - x0) / dx,
                         indexing='ij')
    uu = nd.map_coordinates(U, [GY, GX], order=1, mode='nearest')
    vv = nd.map_coordinates(V, [GY, GX], order=1, mode='nearest')
    return float(uu.mean()), float(vv.mean())


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    ra = A - G
    rb = B - G
    A0 = nd.gaussian_filter(ra, 0.8) - nd.gaussian_filter(ra, 4.0)
    B0 = nd.gaussian_filter(rb, 0.8) - nd.gaussian_filter(rb, 4.0)
    Bspl = nd.spline_filter(B0, order=3, mode='nearest')

    # Pass 0: wide 3 x 3 grid over almost the whole window.
    xs3 = 31.5 + 32.0 * np.arange(3)
    ys3 = xs3.copy()
    L0, sig0, R0 = 60, 18.0, 10
    r0u = np.zeros((3, 3))
    r0v = np.zeros((3, 3))
    m0 = np.zeros((3, 3), bool)

    for j, yc in enumerate(ys3):
        for i, xc in enumerate(xs3):
            du, dv, q, z = _corr(A0, B0, xc, yc, L0, sig0, R0)
            if z > 3.2 and q > 0.02 and du * du + dv * dv < 100.0:
                r0u[j, i] = du
                r0v[j, i] = dv
                m0[j, i] = True

    U0 = _fill(r0u, m0, 1.1)
    V0 = _fill(r0v, m0, 1.1)

    # Pass 1: 5 x 5 grid, 48-pixel deformed interrogation.
    xs5 = 31.5 + 16.0 * np.arange(5)
    ys5 = xs5.copy()
    Bw1 = _warp(Bspl, U0, V0, 31.5, 31.5, 32.0, 32.0, order=1)
    u0n = _eval_grid(U0, 31.5, 31.5, 32.0, 32.0, xs5, ys5, order=1)
    v0n = _eval_grid(V0, 31.5, 31.5, 32.0, 32.0, xs5, ys5, order=1)

    R1 = 10 if int(m0.sum()) < 2 else 7
    r1u = np.zeros((5, 5))
    r1v = np.zeros((5, 5))
    m1 = np.zeros((5, 5), bool)
    lim1 = 10.5 if R1 >= 10 else 7.5

    for j, yc in enumerate(ys5):
        for i, xc in enumerate(xs5):
            du, dv, q, z = _corr(A0, Bw1, xc, yc, 48, 15.0, R1)
            if z > 3.5 and q > 0.02 and du * du + dv * dv < lim1 * lim1:
                r1u[j, i] = du
                r1v[j, i] = dv
                m1[j, i] = True

    U1 = u0n + _fill(r1u, m1, 1.2)
    V1 = v0n + _fill(r1v, m1, 1.2)

    # Pass 2: same grid, 40-pixel deformed interrogation.
    Bw2 = _warp(Bspl, U1, V1, 31.5, 31.5, 16.0, 16.0, order=3)
    R2 = 6 if int(m1.sum()) < 2 else 4
    r2u = np.zeros((5, 5))
    r2v = np.zeros((5, 5))
    m2 = np.zeros((5, 5), bool)
    lim2 = 6.5 if R2 >= 6 else 4.5

    for j, yc in enumerate(ys5):
        for i, xc in enumerate(xs5):
            du, dv, q, z = _corr(A0, Bw2, xc, yc, 40, 13.5, R2)
            if z > 3.8 and q > 0.02 and du * du + dv * dv < lim2 * lim2:
                r2u[j, i] = du
                r2v[j, i] = dv
                m2[j, i] = True

    U2 = U1 + _fill(r2u, m2, 1.2)
    V2 = V1 + _fill(r2v, m2, 1.2)

    # Pass 3: local fine grid around the centre, 20-pixel interrogation.
    Bw3 = _warp(Bspl, U2, V2, 31.5, 31.5, 16.0, 16.0, order=3)
    xsf = 47.5 + 8.0 * np.arange(5)
    ysf = xsf.copy()
    u2n = _eval_grid(U2, 31.5, 31.5, 16.0, 16.0, xsf, ysf, order=3)
    v2n = _eval_grid(V2, 31.5, 31.5, 16.0, 16.0, xsf, ysf, order=3)

    rfu = np.zeros((5, 5))
    rfv = np.zeros((5, 5))
    mf = np.zeros((5, 5), bool)

    for j, yc in enumerate(ysf):
        for i, xc in enumerate(xsf):
            du, dv, q, z = _corr(A0, Bw3, xc, yc, 20, 6.8, 3)
            if z > 4.2 and q > 0.03 and du * du + dv * dv < 3.3 * 3.3:
                rfu[j, i] = du
                rfv[j, i] = dv
                mf[j, i] = True

    if mf[1:4, 1:4].any():
        Uf = u2n + _fill(rfu, mf, 1.5)
        Vf = v2n + _fill(rfv, mf, 1.5)
        return _average_centre(Uf, Vf, 47.5, 47.5, 8.0, 8.0)

    return _average_centre(U2, V2, 31.5, 31.5, 16.0, 16.0)
