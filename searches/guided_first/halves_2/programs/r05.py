import numpy as np
from scipy import ndimage as ndi
from scipy import signal

# 9-point quadratic fit basis for 3x3 peak interpolation.
_XY = [(x, y) for y in (-1.0, 0.0, 1.0) for x in (-1.0, 0.0, 1.0)]
_M9 = np.array([[1.0, x, y, x * x, x * y, y * y] for x, y in _XY], float)
_PINV9 = np.linalg.pinv(_M9)


def _peak2d(C):
    """Return (dy, dx, peak_value, on_boundary) for a small correlation surface."""
    rows, cols = C.shape
    j, i = np.unravel_index(np.argmax(C), C.shape)
    pk = float(C[j, i])
    R = (rows - 1) // 2
    edge = (j == 0 or j == rows - 1 or i == 0 or i == cols - 1)

    ox = oy = 0.0
    ok = False
    if 0 < j < rows - 1 and 0 < i < cols - 1:
        D = C[j - 1:j + 2, i - 1:i + 2].astype(float)
        base = D.min()
        V = np.log(np.maximum(D - base + 0.02, 1e-5)).ravel()
        coef = _PINV9 @ V
        hxx = 2.0 * coef[3]
        hxy = coef[4]
        hyy = 2.0 * coef[5]
        det = hxx * hyy - hxy * hxy
        if hxx < -1e-8 and det > 1e-10:
            try:
                off = -np.linalg.solve(
                    np.array([[hxx, hxy], [hxy, hyy]], float),
                    np.array([coef[1], coef[2]], float),
                )
                if abs(off[0]) <= 1.05 and abs(off[1]) <= 1.05:
                    ox, oy = float(off[0]), float(off[1])
                    ok = True
            except np.linalg.LinAlgError:
                ok = False

        if not ok:
            denx = C[j, i - 1] - 2.0 * C[j, i] + C[j, i + 1]
            deny = C[j - 1, i] - 2.0 * C[j, i] + C[j + 1, i]
            if denx < -1e-10:
                ox = float(np.clip(0.5 * (C[j, i - 1] - C[j, i + 1]) / denx, -0.7, 0.7))
            if deny < -1e-10:
                oy = float(np.clip(0.5 * (C[j - 1, i] - C[j + 1, i]) / deny, -0.7, 0.7))

    dx = (i - R) + ox
    dy = (j - R) + oy
    return float(dy), float(dx), pk, edge


def _prep(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    R -= np.median(R)
    M = (ndi.gaussian_filter(R, 0.9, mode="nearest")
         - ndi.gaussian_filter(R, 2.7, mode="nearest"))
    q50, q25 = np.percentile(M, [50.0, 25.0])
    sig = (q50 - q25) / 0.67448975
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = 1.4826 * float(np.median(np.abs(M - q50)))
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = float(np.std(M)) + 1e-8
    M = M / sig
    # Keep the bright tracer response, suppress the noise floor.
    P = np.maximum(M - 0.20, 0.0)
    return np.minimum(P, 8.0)


def _global_shift(P, Q):
    a = P - P.mean()
    b = Q - Q.mean()
    n = P.shape[0]
    F = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 8
    c = n // 2
    S = F[c - R:c + R + 1, c - R:c + R + 1]
    dy, dx, pk, edge = _peak2d(S)
    return float(np.clip(dx, -8.2, 8.2)), float(np.clip(dy, -8.2, 8.2))


def _coarse(P, Q):
    """Coarse nodal normalized correlations on a 5x5 grid."""
    ic = np.array([24, 44, 64, 84, 104], int)
    centers = ic.astype(float) - 0.5
    w, R = 32, 8
    h = w // 2
    g = np.arange(w, dtype=float) - (w - 1) / 2.0
    w1 = np.exp(-0.5 * (g / 8.0) ** 2)
    W = w1[:, None] * w1[None, :]
    SW = float(W.sum())

    eb = ndi.gaussian_filter(Q * Q, 8.0, mode="constant")
    dg = np.arange(-R, R + 1, dtype=float)
    U = np.zeros((5, 5), float)
    V = np.zeros((5, 5), float)
    wt = np.zeros((5, 5), float)
    valid = np.zeros((5, 5), bool)

    for jj, cy in enumerate(ic):
        for ii, cx in enumerate(ic):
            A = P[cy - h:cy + h, cx - h:cx + h]
            Breg = Q[cy - 24:cy + 24, cx - 24:cx + 24]
            ma = float((W * A).sum() / SW)
            Ac = (A - ma) * W
            varA = float((W * (A - ma) ** 2).sum())
            if varA < 1e-10:
                continue

            num = signal.fftconvolve(Breg, Ac[::-1, ::-1], mode="valid")
            yy = (cy - 0.5) + dg[:, None] + np.zeros((1, 2 * R + 1))
            xx = (cx - 0.5) + dg[None, :] + np.zeros((2 * R + 1, 1))
            ebs = ndi.map_coordinates(eb, [yy, xx], order=1, mode="nearest")
            C = num / np.sqrt(np.maximum(ebs, 1e-12))
            dy, dx, pk, edge = _peak2d(C)
            conf = pk / np.sqrt(max(varA * SW, 1e-12))
            if (not np.isfinite(conf)) or conf < 0.075:
                continue

            U[jj, ii] = np.clip(dx, -8.2, 8.2)
            V[jj, ii] = np.clip(dy, -8.2, 8.2)
            wt[jj, ii] = max(conf, 0.0) ** 2
            valid[jj, ii] = True

    sw = float(wt.sum())
    if sw > 1e-12:
        fu = float((U * wt).sum() / sw)
        fv = float((V * wt).sum() / sw)
    else:
        fu, fv = _global_shift(P, Q)

    if valid.sum() < 3:
        fu, fv = _global_shift(P, Q)

    U[~valid] = fu
    V[~valid] = fv
    U = np.clip(U, -8.2, 8.2)
    V = np.clip(V, -8.2, 8.2)

    Y, X = np.mgrid[:128, :128].astype(float)
    gy = (Y - centers[0]) / 20.0
    gx = (X - centers[0]) / 20.0
    du = ndi.map_coordinates(U, [gy, gx], order=1, mode="nearest")
    dv = ndi.map_coordinates(V, [gy, gx], order=1, mode="nearest")
    return du, dv


_NODE_I = np.array([23 + 8 * k for k in range(11)], int)


def _sample_nodes(A):
    """Bilinear sample at the half-pixel nodal positions 23.5 + 8k."""
    iy = _NODE_I[:, None]
    ix = _NODE_I[None, :]
    return 0.25 * (A[iy, ix] + A[iy + 1, ix] + A[iy, ix + 1] + A[iy + 1, ix + 1])


def _smooth_nodes(V, W, sig, fallback):
    num = ndi.gaussian_filter(V * W, sig, mode="constant", truncate=2.0)
    den = ndi.gaussian_filter(W, sig, mode="constant", truncate=2.0)
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), fallback)


def _resid_nodes(P, Qw, sigma, R):
    """Dense shift/filter normalized correlation at 11x11 half-pixel nodes."""
    mode = "constant"
    p0 = ndi.gaussian_filter(P, sigma, mode=mode, truncate=2.0)
    p2 = ndi.gaussian_filter(P * P, sigma, mode=mode, truncate=2.0)
    q0 = ndi.gaussian_filter(Qw, sigma, mode=mode, truncate=2.0)
    q2 = ndi.gaussian_filter(Qw * Qw, sigma, mode=mode, truncate=2.0)

    p0n = _sample_nodes(p0).ravel()
    vpn = np.maximum(_sample_nodes(p2).ravel() - p0n * p0n, 0.0)

    n = Qw.shape[0]
    Qpad = np.pad(Qw, R, mode="constant")
    q0pad = np.pad(q0, R, mode="constant")
    q2pad = np.pad(q2, R, mode="constant")

    nn = 121
    C = np.zeros((2 * R + 1, 2 * R + 1, nn), float)
    for j, dy in enumerate(range(-R, R + 1)):
        for i, dx in enumerate(range(-R, R + 1)):
            Qs = Qpad[R + dy:R + dy + n, R + dx:R + dx + n]
            q0s_full = q0pad[R + dy:R + dy + n, R + dx:R + dx + n]
            q2s_full = q2pad[R + dy:R + dy + n, R + dx:R + dx + n]

            # G*(P*Qs) - G*P * G*Qs  (local Q mean sampled at x+d)
            num_full = ndi.gaussian_filter(P * Qs, sigma, mode=mode, truncate=2.0) - p0 * q0s_full

            numn = _sample_nodes(num_full).ravel()
            q0n = _sample_nodes(q0s_full).ravel()
            q2n = _sample_nodes(q2s_full).ravel()
            vqn = np.maximum(q2n - q0n * q0n, 0.0)

            den = np.sqrt(vpn * vqn)
            good = (vpn > 1e-3) & (vqn > 1e-3) & (den > 1e-6)
            C[j, i, :] = np.where(good, numn / np.maximum(den, 1e-9), 0.0)

    du = np.zeros(nn, float)
    dv = np.zeros(nn, float)
    wt = np.zeros(nn, float)

    for k in range(nn):
        Surf = C[:, :, k]
        dyk, dxk, pk, edge = _peak2d(Surf)
        du[k] = dxk
        dv[k] = dyk
        w = max(pk, 0.0) ** 2 * float(np.clip(vpn[k] / 0.30, 0.05, 3.0))
        if edge:
            w *= 0.10
        if pk < 0.03:
            w *= 0.03
        wt[k] = w

    return du.reshape(11, 11), dv.reshape(11, 11), wt.reshape(11, 11)


def _fit_residual_grid(du, dv, wt):
    sw = float(wt.sum())
    if (not np.isfinite(sw)) or sw < 1e-12:
        z = np.zeros((11, 11), float)
        return z, z.copy()
    fu = float((du * wt).sum() / sw)
    fv = float((dv * wt).sum() / sw)

    # First robust neighbourhood prediction, then downweight false peaks.
    pu = _smooth_nodes(du, wt, 1.20, fu)
    pv = _smooth_nodes(dv, wt, 1.20, fv)
    diff = np.hypot(du - pu, dv - pv)
    rob = 1.0 / (1.0 + (diff / 0.75) ** 2)
    w2 = wt * rob

    U = _smooth_nodes(du, w2, 0.85, fu)
    V = _smooth_nodes(dv, w2, 0.85, fv)
    return U, V


def _dense_nodes(G, Y, X):
    gy = (Y - 23.5) / 8.0
    gx = (X - 23.5) / 8.0
    return ndi.map_coordinates(G, [gy, gx], order=1, mode="nearest")


def _warp(Q, U, V, Y, X):
    return ndi.map_coordinates(Q, [Y + V, X + U], order=1, mode="nearest")


def _corr_center(P, Qw, sigma, R):
    """Exact Gaussian-weighted ZNCC around the half-pixel window centre."""
    L = int(np.ceil(3.0 * sigma)) + R + 2
    y0, y1 = 64 - L, 64 + L
    x0, x1 = 64 - L, 64 + L
    if y0 - R < 0 or x0 - R < 0 or y1 + R > 128 or x1 + R > 128:
        L = min(63, L)
        y0, y1 = 64 - L, 64 + L
        x0, x1 = 64 - L, 64 + L

    P0 = P[y0:y1, x0:x1]
    yy = np.arange(y0, y1, dtype=float)[:, None] - 63.5
    xx = np.arange(x0, x1, dtype=float)[None, :] - 63.5
    W = np.exp(-0.5 * (yy * yy + xx * xx) / (sigma * sigma))
    SW = float(W.sum()) + 1e-15

    pm = float((W * P0).sum() / SW)
    Pc = P0 - pm
    varP = float((W * Pc * Pc).sum())
    if varP < 1e-8:
        return 0.0, 0.0, 0.0, True

    C = np.zeros((2 * R + 1, 2 * R + 1), float)
    WP = W * Pc
    for j, dy in enumerate(range(-R, R + 1)):
        for i, dx in enumerate(range(-R, R + 1)):
            Qp = Qw[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            qm = float((W * Qp).sum() / SW)
            Qc = Qp - qm
            varQ = float((W * Qc * Qc).sum())
            if varQ < 1e-8:
                C[j, i] = 0.0
            else:
                num = float((WP * Qc).sum())
                C[j, i] = num / np.sqrt(max(varP * varQ, 1e-12))

    dyk, dxk, pk, edge = _peak2d(C)
    return dyk, dxk, pk, edge


def estimate(A, B, G):
    P = _prep(A, G)
    Q = _prep(B, G)

    # Particle-density estimate controls correlation-window width.
    mx = ndi.maximum_filter(P, size=3, mode="nearest")
    mask = (P >= mx) & (P > 0.80)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False
    npart = int(np.count_nonzero(mask))
    dens = max(float(npart), 1.0) / (128.0 * 128.0)

    s0 = float(np.clip(np.sqrt(10.0 / (2.0 * np.pi * dens)), 4.2, 8.5))
    s1 = float(np.clip(np.sqrt(7.0 / (2.0 * np.pi * dens)), 3.6, 7.0))
    sf = float(np.clip(np.sqrt(4.0 / (2.0 * np.pi * dens)), 3.2, 6.5))

    Y, X = np.mgrid[:128, :128].astype(float)

    # Coarse local field from normalized block correlations.
    U, V = _coarse(P, Q)

    # First deformation residual pass.
    Qw = _warp(Q, U, V, Y, X)
    du, dv, wt = _resid_nodes(P, Qw, s0, 3)
    NUr, NVr = _fit_residual_grid(du, dv, wt)
    U = U + _dense_nodes(NUr, Y, X)
    V = V + _dense_nodes(NVr, Y, X)

    # Second, sharper residual pass.
    Qw = _warp(Q, U, V, Y, X)
    du, dv, wt = _resid_nodes(P, Qw, s1, 2)
    NUr, NVr = _fit_residual_grid(du, dv, wt)
    U = U + _dense_nodes(NUr, Y, X)
    V = V + _dense_nodes(NVr, Y, X)

    # Central mean over pixels 59..68 (centre 63.5) before local correction.
    uc = float(np.mean(U[59:69, 59:69]))
    vc = float(np.mean(V[59:69, 59:69]))

    # Final exact local residual correlation at the requested half-pixel centre.
    Qw = _warp(Q, U, V, Y, X)
    rdy, rdx, pk, edge = _corr_center(P, Qw, sf, 3)
    alpha = float(np.clip((pk - 0.05) / 0.20, 0.0, 1.0))
    if edge:
        alpha *= 0.5
    if np.isfinite(rdx) and np.isfinite(rdy) and np.isfinite(alpha):
        uc += alpha * rdx
        vc += alpha * rdy

    if not np.isfinite(uc) or not np.isfinite(vc):
        gu, gv = _global_shift(P, Q)
        return float(gu), float(gv)
    return uc, vc
