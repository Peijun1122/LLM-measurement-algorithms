import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-14:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _make_taper(w):
    h = np.hanning(w)
    t = 0.25 + 0.75 * h
    T = np.outer(t, t)
    T /= T.sum()
    c = (w - 1) / 2.0
    d = np.arange(w, dtype=float) - c
    var = float((t * d * d).sum() / t.sum())
    return T, var


def _corr_patch(A, B, cy, cx, w, R, taper, nfft):
    c0 = (w - 1) / 2.0
    ty = int(np.floor(cy - c0 + 0.5))
    tx = int(np.floor(cx - c0 + 0.5))
    S = w + 2 * R
    by, bx = ty - R, tx - R

    if ty < 0 or tx < 0 or by < 0 or bx < 0:
        return None
    if ty + w > A.shape[0] or tx + w > A.shape[1]:
        return None
    if by + S > B.shape[0] or bx + S > B.shape[1]:
        return None

    AP = A[ty:ty + w, tx:tx + w]
    meanA = float((taper * AP).sum())
    A0 = AP - meanA
    Aweight = taper * A0
    EA = float((Aweight * Aweight).sum())
    if EA < 1e-12:
        return None

    BW = B[by:by + S, bx:bx + S].astype(float)
    BW -= BW.mean()

    K = Aweight[::-1, ::-1]
    FB = np.fft.rfft2(BW, s=(nfft, nfft))
    FK = np.fft.rfft2(K, s=(nfft, nfft))
    conv = np.fft.irfft2(FB * FK, s=(nfft, nfft))
    C = conv[w - 1:w - 1 + 2 * R + 1, w - 1:w - 1 + 2 * R + 1]

    iy, ix = np.unravel_index(np.argmax(C), C.shape)
    iy = int(iy)
    ix = int(ix)
    peak = float(C[iy, ix])

    dy = _p3(float(C[iy, ix - 1]), peak, float(C[iy, ix + 1])) \
        if 0 < ix < 2 * R else 0.0
    dx = _p3(float(C[iy - 1, ix]), peak, float(C[iy + 1, ix])) \
        if 0 < iy < 2 * R else 0.0

    BP = BW[iy:iy + w, ix:ix + w]
    mB = float((taper * BP).sum())
    BP0 = BP - mB
    EB = float((taper * BP0 * BP0).sum())
    q = 0.0
    if EB > 1e-12:
        q = peak / (np.sqrt(EA * EB) + 1e-12)
        q = float(np.clip(q, 0.0, 1.0))
    if ix == 0 or ix == 2 * R or iy == 0 or iy == 2 * R:
        q *= 0.6

    shift_u = (ix - R) + dy
    shift_v = (iy - R) + dx
    return cy, cx, shift_u, shift_v, q


def _basis_rows(cx, cy):
    x = (np.asarray(cx, float) - 63.5) / 20.0
    y = (np.asarray(cy, float) - 63.5) / 20.0
    one = np.ones_like(x)
    return np.stack([one, x, y, x * x, x * y, y * y], axis=1)


def _fit_field(rows, sigma_sp, var_patch):
    if len(rows) < 7:
        return None
    arr = np.asarray(rows, dtype=float)
    cy = arr[:, 0]
    cx = arr[:, 1]
    du = arr[:, 2]
    dv = arr[:, 3]
    quality = np.clip(arr[:, 4], 0.0, 1.0)

    B = _basis_rows(cx, cy)
    Z = np.stack([du, dv], axis=1)

    r2 = (cx - 63.5) ** 2 + (cy - 63.5) ** 2
    spatial = np.exp(-r2 / (2.0 * sigma_sp * sigma_sp)) + 0.01
    wq = 0.05 + 0.95 * quality * quality
    base = spatial * wq

    w = base.copy()
    coef = None
    for it in range(6):
        Bw = B * np.sqrt(np.maximum(w, 1e-12))[:, None]
        Zw = Z * np.sqrt(np.maximum(w, 1e-12))[:, None]
        H = Bw.T @ Bw
        tr = float(np.trace(H)) / 6.0 + 1e-12
        reg = np.array([0.0, 1e-5, 1e-5, 3e-4, 3e-4, 3e-4]) * tr
        H = H + np.diag(reg + 1e-12)
        rhs = Bw.T @ Zw
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coef, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
        if not np.all(np.isfinite(coef)):
            return None
        if it == 5:
            break
        res = Z - B @ coef
        rr = np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2)
        med = float(np.median(rr))
        tau = max(1.4826 * med, 0.075)
        rob = 1.0 / (1.0 + (rr / (2.2 * tau)) ** 2)
        w = base * rob

    # Patch correlation measures the taper-weighted average over the patch.
    # For a quadratic field, E[model(patch)] = model(center) + (qxx+qyy)*var/400.
    # Remove that known bias from the constant coefficient.
    fac = var_patch / 400.0
    coef[0, :] -= (coef[3, :] + coef[5, :]) * fac
    return coef


def _eval_field(coef, X, Y):
    if coef is None:
        return np.zeros_like(X, dtype=float), np.zeros_like(Y, dtype=float)
    x = (X - 63.5) / 20.0
    y = (Y - 63.5) / 20.0
    x2 = x * x
    y2 = y * y
    xy = x * y
    U = coef[0, 0] + coef[1, 0] * x + coef[2, 0] * y + \
        coef[3, 0] * x2 + coef[4, 0] * xy + coef[5, 0] * y2
    V = coef[0, 1] + coef[1, 1] * x + coef[2, 1] * y + \
        coef[3, 1] * x2 + coef[4, 1] * xy + coef[5, 1] * y2
    return U, V


def _grid_measure(A, B, spacing, half, w, R, nfft, taper):
    center = 63.5
    rows = []
    for ky in range(-half, half + 1):
        cy = center + spacing * ky
        for kx in range(-half, half + 1):
            cx = center + spacing * kx
            res = _corr_patch(A, B, cy, cx, w, R, taper, nfft)
            if res is not None:
                rows.append(res)
    return rows


def _warp(Bimg, coef, Y, X):
    U, V = _eval_field(coef, X, Y)
    U = np.clip(U, -11.0, 11.0)
    V = np.clip(V, -11.0, 11.0)
    return nd.map_coordinates(Bimg, [Y + V, X + U], order=3, mode='nearest')


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Remove fixed camera background and slow illumination residual.
    P = A - G
    Q = B - G
    P = P - nd.gaussian_filter(P, 12.0, mode='nearest')
    Q = Q - nd.gaussian_filter(Q, 12.0, mode='nearest')

    # Particle-scale band-pass: suppress noise and large structures.
    C = nd.gaussian_filter(P, 0.55, mode='nearest') - \
        nd.gaussian_filter(P, 3.8, mode='nearest')
    D = nd.gaussian_filter(Q, 0.55, mode='nearest') - \
        nd.gaussian_filter(Q, 3.8, mode='nearest')
    C -= np.median(C)
    D -= np.median(D)

    Y, X = np.mgrid[:128, :128].astype(float)

    # Pass 1: wide context, full-range search.
    tap1, var1 = _make_taper(24)
    rows1 = _grid_measure(C, D, spacing=12.0, half=2, w=24, R=9,
                          nfft=72, taper=tap1)
    coef = _fit_field(rows1, sigma_sp=28.0, var_patch=var1)
    if coef is None:
        coef = np.zeros((6, 2), dtype=float)

    # Pass 2: warp by the coarse field, then measure residuals on a denser grid.
    Dw = _warp(D, coef, Y, X)
    tap2, var2 = _make_taper(18)
    rows2 = _grid_measure(C, Dw, spacing=7.0, half=3, w=18, R=4,
                          nfft=48, taper=tap2)
    rc = _fit_field(rows2, sigma_sp=17.0, var_patch=var2)
    if rc is not None:
        coef = coef + rc

    # Pass 3: another deformation step, tighter local weighting and small search.
    Dw = _warp(D, coef, Y, X)
    rows3 = _grid_measure(C, Dw, spacing=10.0, half=2, w=18, R=2,
                          nfft=40, taper=tap2)
    rc3 = _fit_field(rows3, sigma_sp=16.0, var_patch=var2)
    if rc3 is not None:
        coef = coef + rc3

    # Mean over the central 10x10 pixels: E[(x-63.5)^2] = E[(y-63.5)^2] = 8.25.
    cur = 8.25 / 400.0
    u = float(coef[0, 0] + (coef[3, 0] + coef[5, 0]) * cur)
    v = float(coef[0, 1] + (coef[3, 1] + coef[5, 1]) * cur)

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 12.0 or abs(v) > 12.0:
        coef1 = _fit_field(rows1, sigma_sp=28.0, var_patch=var1)
        if coef1 is not None:
            u = float(coef1[0, 0] + (coef1[3, 0] + coef1[5, 0]) * cur)
            v = float(coef1[0, 1] + (coef1[3, 1] + coef1[5, 1]) * cur)
        else:
            u, v = 0.0, 0.0

    return u, v
