import numpy as np
from scipy import ndimage as nd

_N = 128
_Y, _X = np.mgrid[:128, :128].astype(float)
_NODES = np.array([40.0, 48.0, 56.0, 64.0, 72.0, 80.0, 88.0], float)
_GY = (_Y - 40.0) / 8.0
_GX = (_X - 40.0) / 8.0

# 2-D quadratic fit pseudo-inverse for a 3x3 correlation peak patch.
_o = np.arange(-1.0, 2.0)
_OY, _OX = np.meshgrid(_o, _o, indexing='ij')
_dx = _OX.ravel().astype(float)
_dy = _OY.ravel().astype(float)
_B = np.stack(
    [np.ones(9), _dx, _dy, 0.5 * _dx * _dx, _dx * _dy, 0.5 * _dy * _dy],
    axis=1,
)
_PINV = np.linalg.pinv(_B)


def _make_window(S, sigma):
    c = (S - 1) / 2.0
    yy, xx = np.mgrid[:S, :S].astype(float)
    r2 = (xx - c) ** 2 + (yy - c) ** 2
    w = np.exp(-r2 / (2.0 * sigma * sigma))
    return w, np.sqrt(w), float(w.sum())


def _prep(I, G):
    P = np.asarray(I, float) - np.asarray(G, float)
    P = P - nd.gaussian_filter(P, 6.0, mode='nearest')
    P = nd.gaussian_filter(P, 0.55, mode='nearest')
    return P


def _parabola(l, c, r):
    den = l - 2.0 * c + r
    if den >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / den, -0.75, 0.75))


def _subpix(C, gy, gx):
    vals = C[gy - 1:gy + 2, gx - 1:gx + 2].ravel()
    co = _PINV @ vals
    gxv, gyv = co[1], co[2]
    hxx, hxy, hyy = co[3], co[4], co[5]
    det = hxx * hyy - hxy * hxy
    if np.isfinite(det) and hxx < -1e-12 and det > 1e-15:
        ox = -(hyy * gxv - hxy * gyv) / det
        oy = -(-hxy * gxv + hxx * gyv) / det
        if np.isfinite(ox) and np.isfinite(oy) and abs(ox) <= 0.9 and abs(oy) <= 0.9:
            return float(np.clip(ox, -0.75, 0.75)), float(np.clip(oy, -0.75, 0.75))
    ox = _parabola(C[gy, gx - 1], C[gy, gx], C[gy, gx + 1])
    oy = _parabola(C[gy - 1, gx], C[gy, gx], C[gy + 1, gx])
    return ox, oy


def _patch_corr(Aw, Bw, cy, cx, S, w, sw, wsum, R, qthr):
    half = S // 2
    a = Aw[cy - half:cy + half + 1, cx - half:cx + half + 1]
    b = Bw[cy - half:cy + half + 1, cx - half:cx + half + 1]

    ma = float((a * w).sum() / wsum)
    mb = float((b * w).sum() / wsum)
    a = (a - ma) * sw
    b = (b - mb) * sw

    N = 64
    o = (N - S) // 2
    ap = np.zeros((N, N), float)
    bp = np.zeros((N, N), float)
    ap[o:o + S, o:o + S] = a
    bp[o:o + S, o:o + S] = b

    FA = np.fft.rfft2(ap)
    FB = np.fft.rfft2(bp)
    C = np.fft.fftshift(np.fft.irfft2(np.conj(FA) * FB, s=(N, N)))

    mid = N // 2
    sub = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    if iy == 0 or ix == 0 or iy == 2 * R or ix == 2 * R:
        return 0.0, 0.0, 0.0

    peak = float(sub[iy, ix])
    sd = float(sub.std())
    if peak <= 0.0 or sd <= 1e-12:
        return 0.0, 0.0, 0.0
    q = (peak - float(sub.mean())) / sd
    if q < qthr:
        return 0.0, 0.0, 0.0
    wt = float(np.clip((q - qthr + 0.5) / 2.5, 0.05, 1.0))

    gy = mid - R + iy
    gx = mid - R + ix
    ox, oy = _subpix(C, gy, gx)
    dx = float(gx - mid) + ox
    dy = float(gy - mid) + oy
    lim = R + 0.8
    dx = float(np.clip(dx, -lim, lim))
    dy = float(np.clip(dy, -lim, lim))
    return dx, dy, wt


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    q = slice(24, 104)
    sc = np.sqrt(0.5 * (float(np.mean(PA[q, q] ** 2)) + float(np.mean(PB[q, q] ** 2))))
    if not np.isfinite(sc) or sc < 1e-12:
        return 0.0, 0.0
    PA /= sc
    PB /= sc

    PAf = nd.spline_filter(PA, order=3, mode='nearest')
    PBf = nd.spline_filter(PB, order=3, mode='nearest')

    UG = np.zeros((7, 7), float)
    VG = np.zeros((7, 7), float)

    passes = (
        (39, 8.5, 9, 0.75, 3.5),
        (39, 8.0, 4, 0.55, 3.1),
        (35, 7.5, 2, 0.40, 2.5),
        (35, 7.5, 2, 0.32, 2.3),
    )

    for S, sigma, R, sm, qthr in passes:
        Ufull = nd.map_coordinates(UG, [_GY, _GX], order=3, mode='nearest')
        Vfull = nd.map_coordinates(VG, [_GY, _GX], order=3, mode='nearest')
        Ufull = np.clip(Ufull, -10.0, 10.0)
        Vfull = np.clip(Vfull, -10.0, 10.0)

        # Exchange-symmetric midpoint deformation.
        Aw = nd.map_coordinates(
            PAf, [_Y - 0.5 * Vfull, _X - 0.5 * Ufull],
            order=3, mode='nearest', prefilter=False
        )
        Bw = nd.map_coordinates(
            PBf, [_Y + 0.5 * Vfull, _X + 0.5 * Ufull],
            order=3, mode='nearest', prefilter=False
        )

        w, sw, wsum = _make_window(S, sigma)
        dU = np.zeros((7, 7), float)
        dV = np.zeros((7, 7), float)
        QW = np.zeros((7, 7), float)

        for j in range(7):
            cy = int(_NODES[j])
            for i in range(7):
                cx = int(_NODES[i])
                du, dv, wt = _patch_corr(
                    Aw, Bw, cy, cx, S, w, sw, wsum, R, qthr
                )
                dU[j, i] = du
                dV[j, i] = dv
                QW[j, i] = wt

        if QW.sum() <= 1e-9:
            break

        den = nd.gaussian_filter(QW, sm, mode='nearest')
        nu = nd.gaussian_filter(QW * dU, sm, mode='nearest')
        nv = nd.gaussian_filter(QW * dV, sm, mode='nearest')
        ok = den > 1e-8
        if not np.any(ok):
            break
        UG[ok] += nu[ok] / den[ok]
        VG[ok] += nv[ok] / den[ok]
        UG = np.clip(UG, -10.0, 10.0)
        VG = np.clip(VG, -10.0, 10.0)

    # Mean of the reconstructed field over the central 10x10 pixels.
    gyc = _GY[59:69, 59:69]
    gxc = _GX[59:69, 59:69]
    uc = nd.map_coordinates(UG, [gyc, gxc], order=3, mode='nearest')
    vc = nd.map_coordinates(VG, [gyc, gxc], order=3, mode='nearest')
    return float(np.mean(uc)), float(np.mean(vc))
