import numpy as np
from scipy import ndimage as nd


def _gf(X, s):
    return nd.gaussian_filter(X, s, mode="reflect", truncate=2.5)


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= np.median(D)
    D -= nd.gaussian_filter(D, 5.0)
    D -= np.median(D)
    s = 1.4826 * np.median(np.abs(D)) + 1e-6
    D /= s
    return np.clip(D, -8.0, 8.0)


def _roll(F, ky, kx):
    return np.roll(F, (-ky, -kx), axis=(0, 1))


def _half0(F):
    # cubic convolution at y + 0.5
    return (-np.roll(F, 1, axis=0) + 9.0 * F +
            9.0 * np.roll(F, -1, axis=0) -
            np.roll(F, -2, axis=0)) / 16.0


def _half1(F):
    return (-np.roll(F, 1, axis=1) + 9.0 * F +
            9.0 * np.roll(F, -1, axis=1) -
            np.roll(F, -2, axis=1)) / 16.0


def _shift_cubic(F, ny, nx):
    # Evaluate F(y + ny/2, x + nx/2); only integer or half-pixel shifts occur.
    ky = ny // 2
    kx = nx // 2
    out = _roll(F, ky, kx)
    if ny % 2 != 0:
        out = _half0(out)
    if nx % 2 != 0:
        out = _half1(out)
    return out


def _shift_linear(F, ny, nx):
    ky = ny // 2
    kx = nx // 2
    out = _roll(F, ky, kx)
    if ny % 2 != 0:
        out = 0.5 * (out + _roll(F, ky + 1, kx))
    if nx % 2 != 0:
        if ny % 2 != 0:
            a = out
            b = 0.5 * (_roll(F, ky, kx + 1) +
                       _roll(F, ky + 1, kx + 1))
            out = 0.5 * (a + b)
        else:
            out = 0.5 * (out + _roll(F, ky, kx + 1))
    return out


def _take(vol, ind):
    ind = np.clip(ind, 0, vol.shape[0] - 1)
    return np.take_along_axis(vol, ind[None, :, :], axis=0)[0]


def _local_residual(A, B, sigma, R):
    # Symmetric patch correlation: for candidate s compare A(x-s/2), B(x+s/2).
    H, W = A.shape
    mA = _gf(A, sigma)
    mB = _gf(B, sigma)
    eA = np.maximum(_gf(A * A, sigma) - mA * mA, 0.0)
    eB = np.maximum(_gf(B * B, sigma) - mB * mB, 0.0)

    S = 2 * R + 1
    vol = np.empty((S * S, H, W), float)
    k = 0
    for sy in range(-R, R + 1):
        for sx in range(-R, R + 1):
            As = _shift_cubic(A, -sy, -sx)
            Bs = _shift_cubic(B, sy, sx)
            ma = _shift_linear(mA, -sy, -sx)
            mb = _shift_linear(mB, sy, sx)
            ea = np.maximum(_shift_linear(eA, -sy, -sx), 0.0)
            eb = np.maximum(_shift_linear(eB, sy, sx), 0.0)
            C = (_gf(As * Bs, sigma) - ma * mb) / (
                np.sqrt(ea * eb) + 1e-5)
            vol[k] = np.clip(C, -1.2, 1.2)
            k += 1

    idx = np.argmax(vol, axis=0)
    iy = idx // S
    ix = idx % S
    C0 = _take(vol, idx)
    Cx_p = _take(vol, idx + 1)
    Cx_m = _take(vol, idx - 1)
    Cy_p = _take(vol, idx + S)
    Cy_m = _take(vol, idx - S)
    Cpp = _take(vol, idx + S + 1)
    Cpm = _take(vol, idx + S - 1)
    Cmp = _take(vol, idx - S + 1)
    Cmm = _take(vol, idx - S - 1)

    interior = (iy > 0) & (iy < S - 1) & (ix > 0) & (ix < S - 1)

    gx = 0.5 * (Cx_p - Cx_m)
    gy = 0.5 * (Cy_p - Cy_m)
    hxx = Cx_p + Cx_m - 2.0 * C0
    hyy = Cy_p + Cy_m - 2.0 * C0
    hxy = 0.25 * (Cpp + Cmm - Cpm - Cmp)
    det = hxx * hyy - hxy * hxy
    good = interior & (hxx < -1e-8) & (det > 1e-10)

    dx = np.zeros((H, W))
    dy = np.zeros((H, W))
    dx[good] = ((-hyy * gx + hxy * gy)[good] / det[good])
    dy[good] = ((-hxx * gy + hxy * gx)[good] / det[good])
    dx = np.clip(dx, -0.80, 0.80)
    dy = np.clip(dy, -0.80, 0.80)

    rx = (ix - R).astype(float) + dx
    ry = (iy - R).astype(float) + dy

    conf = np.maximum(np.minimum(C0, 1.0) - 0.08, 0.0) ** 2
    conf *= interior.astype(float)
    conf *= np.where(good, 1.0, 0.45)
    return rx, ry, conf


def _smooth_step(r, conf, sigma, thresh=0.025):
    return _gf(conf * r, sigma) / (_gf(conf, sigma) + thresh)


def _count_particles(P):
    mx = nd.maximum_filter(P, size=3)
    return int(np.sum((P == mx) & (P > 3.8)))


def _warp_pair(A, B, U, V, Y, X):
    A = nd.spline_filter(A, order=3, mode="mirror")
    B = nd.spline_filter(B, order=3, mode="mirror")
    Aw = nd.map_coordinates(
        A, [Y - 0.5 * V, X - 0.5 * U],
        order=3, prefilter=False, mode="mirror")
    Bw = nd.map_coordinates(
        B, [Y + 0.5 * V, X + 0.5 * U],
        order=3, prefilter=False, mode="mirror")
    return Aw, Bw


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)
    n = PA.shape[0]

    cnt = 0.5 * (_count_particles(PA) + _count_particles(PB))
    dens = 100.0 * cnt / float(PA.size)
    sig_w = float(np.clip(8.0 * np.sqrt(3.0 / max(dens, 0.6)),
                          5.8, 11.5))

    # Coarse symmetric correlation on a 64-grid; search covers 10 px.
    Ac = nd.gaussian_filter(PA, 0.6)[::2, ::2]
    Bc = nd.gaussian_filter(PB, 0.6)[::2, ::2]
    sig_c = float(np.clip(0.65 * sig_w, 3.5, 7.5))
    rx, ry, cf = _local_residual(Ac, Bc, sig_c, 5)
    rx = _smooth_step(rx, cf, 0.9)
    ry = _smooth_step(ry, cf, 0.9)
    Uc = np.clip(2.0 * rx, -10.5, 10.5)
    Vc = np.clip(2.0 * ry, -10.5, 10.5)

    # Fine field on a central 96 x 96 context; the output is its central 10 x 10.
    k = 16
    m = 96
    Y, X = np.mgrid[k:k + m, k:k + m].astype(float)
    U = nd.map_coordinates(Uc, [Y / 2.0, X / 2.0],
                           order=1, mode="nearest")
    V = nd.map_coordinates(Vc, [Y / 2.0, X / 2.0],
                           order=1, mode="nearest")
    U = np.clip(U, -10.5, 10.5)
    V = np.clip(V, -10.5, 10.5)

    # Pass 1: residual up to 3 px.
    Aw, Bw = _warp_pair(PA, PB, U, V, Y, X)
    rx, ry, cf = _local_residual(Aw, Bw, sig_w, 3)
    U = np.clip(U + _smooth_step(rx, cf, 1.8), -10.5, 10.5)
    V = np.clip(V + _smooth_step(ry, cf, 1.8), -10.5, 10.5)

    # Pass 2: narrower window sharpens curvature and shear.
    Aw, Bw = _warp_pair(PA, PB, U, V, Y, X)
    sig_f = float(np.clip(0.75 * sig_w, 4.6, 9.0))
    rx, ry, cf = _local_residual(Aw, Bw, sig_f, 2)
    U = np.clip(U + _smooth_step(rx, cf, 1.2), -10.5, 10.5)
    V = np.clip(V + _smooth_step(ry, cf, 1.2), -10.5, 10.5)

    # Full coordinates 59..68 correspond to crop indices 43..52.
    u = float(np.mean(U[43:53, 43:53]))
    v = float(np.mean(V[43:53, 43:53]))
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))
