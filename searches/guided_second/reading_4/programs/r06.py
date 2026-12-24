import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view


def _sub3(l, m, r):
    if l > 0.02 * m and r > 0.02 * m and m > 1e-9:
        dl, dm, dr = np.log(l), np.log(m), np.log(r)
        den = dl + dr - 2.0 * dm
        if den < -1e-7:
            d = 0.5 * (dl - dr) / den
            if np.isfinite(d) and abs(d) <= 0.75:
                return float(np.clip(d, -0.6, 0.6))
    den = l + r - 2.0 * m
    if den < -1e-9:
        return float(np.clip(0.5 * (l - r) / den, -0.6, 0.6))
    return 0.0


def _corr(Q, t, W):
    sw = sliding_window_view(Q, (W, W))
    return np.tensordot(sw, t, axes=([2, 3], [0, 1]))


def _initial(a, b):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = 0.5 * (n - 1)
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 30.0 ** 2))
    aa = (a - np.median(a)) * w
    bb = (b - np.median(b)) * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    R = 10
    q = n // 2
    S = C[q - R:q + R + 1, q - R:q + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    pk = float(S[j, i]) - float(np.median(S))
    if pk <= 1e-12:
        return 0.0, 0.0
    dx = _sub3(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < 2 * R else 0.0
    dy = _sub3(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < 2 * R else 0.0
    return float(np.clip(i - R + dx, -9.5, 9.5)), float(np.clip(j - R + dy, -9.5, 9.5))


def _measure_grid(Aw, Bw, W, R, nodes, sig2):
    n = Aw.shape[0]
    h = W // 2
    L = W + 2 * R
    S = 2 * R + 1
    N2 = float(W * W)
    reg = 0.12 * N2 * sig2 + 1e-9

    ma = nd.uniform_filter(Aw, W, mode='constant', cval=0.0)
    va = np.maximum(
        nd.uniform_filter(Aw * Aw, W, mode='constant', cval=0.0) - ma * ma, 0.0
    ) * N2
    mb = nd.uniform_filter(Bw, W, mode='constant', cval=0.0)
    vb = np.maximum(
        nd.uniform_filter(Bw * Bw, W, mode='constant', cval=0.0) - mb * mb, 0.0
    ) * N2

    g = len(nodes)
    RU = np.zeros((g, g), float)
    RV = np.zeros((g, g), float)
    WT = np.zeros((g, g), float)

    for iy, cy in enumerate(nodes):
        for ix, cx in enumerate(nodes):
            sy = cy - h - R
            sx = cx - h - R
            if sy < 0 or sx < 0 or sy + L > n or sx + L > n:
                continue

            TA = Aw[cy - h:cy + h + 1, cx - h:cx + h + 1]
            TB = Bw[cy - h:cy + h + 1, cx - h:cx + h + 1]
            tA = TA - TA.mean()
            tB = TB - TB.mean()
            saA = float(np.sum(tA * tA))
            saB = float(np.sum(tB * tB))
            if saA <= 1e-12 or saB <= 1e-12:
                continue

            QA = Aw[sy:sy + L, sx:sx + L]
            QB = Bw[sy:sy + L, sx:sx + L]
            numF = _corr(QB, tA, W)
            numR = _corr(QA, tB, W)

            vBs = vb[cy - R:cy + R + 1, cx - R:cx + R + 1]
            vAs = va[cy - R:cy + R + 1, cx - R:cx + R + 1]
            CF = numF / (np.sqrt((saA + reg) * (vBs + reg)) + 1e-12)
            CR = numR / (np.sqrt((saB + reg) * (vAs + reg)) + 1e-12)
            C = CF + CR[::-1, ::-1]

            j, i = np.unravel_index(np.argmax(C), C.shape)
            base = float(np.median(C))
            q = float(C[j, i]) - base
            if q < 0.10:
                continue

            edge = (j == 0 or j == S - 1 or i == 0 or i == S - 1)
            if edge:
                dx = dy = 0.0
            else:
                dx = _sub3(
                    float(C[j, i - 1] - base),
                    q,
                    float(C[j, i + 1] - base)
                )
                dy = _sub3(
                    float(C[j - 1, i] - base),
                    q,
                    float(C[j + 1, i] - base)
                )

            u = float(i - R + dx)
            v = float(j - R + dy)

            s4A = float(np.sum((tA * tA) ** 2))
            s4B = float(np.sum((tB * tB) ** 2))
            neA = saA * saA / (s4A + 1e-20)
            neB = saB * saB / (s4B + 1e-20)
            nf = float(np.clip(min(neA, neB) / 18.0, 0.12, 2.5))
            wt = q * q * nf
            if edge:
                wt *= 0.2
            if wt <= 0.0:
                continue

            RU[iy, ix] = u
            RV[iy, ix] = v
            WT[iy, ix] = wt

    return RU, RV, WT


def _smooth_residual(RU, RV, WT, sg):
    if float(WT.sum()) <= 1e-12:
        return None, None
    den = nd.gaussian_filter(WT, sg, mode='nearest', truncate=3.0)
    nu = nd.gaussian_filter(WT * RU, sg, mode='nearest', truncate=3.0)
    nv = nd.gaussian_filter(WT * RV, sg, mode='nearest', truncate=3.0)
    r0u = np.where(den > 1e-12, nu / (den + 1e-12), 0.0)
    r0v = np.where(den > 1e-12, nv / (den + 1e-12), 0.0)

    good = WT > 0.0
    diff = np.hypot(RU - r0u, RV - r0v)
    med = float(np.median(diff[good]))
    delta = max(0.9, 3.0 * med)
    hub = np.minimum(1.0, delta / (diff + 1e-9))
    W2 = WT * hub

    den2 = nd.gaussian_filter(W2, sg, mode='nearest', truncate=3.0)
    nu2 = nd.gaussian_filter(W2 * RU, sg, mode='nearest', truncate=3.0)
    nv2 = nd.gaussian_filter(W2 * RV, sg, mode='nearest', truncate=3.0)
    ru = np.where(den2 > 1e-12, nu2 / (den2 + 1e-12), 0.0)
    rv = np.where(den2 > 1e-12, nv2 / (den2 + 1e-12), 0.0)
    return ru, rv


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    HA = A - G
    HB = B - G
    DA = nd.gaussian_filter(HA, 0.7, mode='nearest') - nd.gaussian_filter(HA, 3.0, mode='nearest')
    DB = nd.gaussian_filter(HB, 0.7, mode='nearest') - nd.gaussian_filter(HB, 3.0, mode='nearest')

    vals = np.concatenate([DA.ravel(), DB.ravel()])
    medv = float(np.median(vals))
    sig = 1.4826 * float(np.median(np.abs(vals - medv)))
    sig2 = max(sig * sig, 1e-8)

    # Soft threshold suppresses rectified noise in dim recordings while keeping tracer peaks.
    thr = 0.25 * sig
    PA = np.maximum(DA - thr, 0.0)
    PB = np.maximum(DB - thr, 0.0)

    if float(PA.sum() + PB.sum()) <= 1e-9:
        return 0.0, 0.0

    u0, v0 = _initial(PA, PB)
    if not (np.isfinite(u0) and np.isfinite(v0)):
        u0 = v0 = 0.0

    n = 128
    Y, X = np.mgrid[:n, :n].astype(float)
    U = np.full((n, n), u0, float)
    V = np.full((n, n), v0, float)

    nodes = (16, 32, 48, 64, 80, 96, 112)
    gy_grid, gx_grid = np.mgrid[:n, :n].astype(float)

    # (W, search radius, grid smoothing sigma in cells, interpolation order, repeats)
    stages = (
        (17, 7, 1.00, 1, 1),
        (13, 4, 0.75, 1, 1),
        (11, 2, 0.55, 3, 2),
    )

    for W, R, sg, order, reps in stages:
        for _ in range(reps):
            yA = Y - 0.5 * V
            xA = X - 0.5 * U
            yB = Y + 0.5 * V
            xB = X + 0.5 * U

            Aw = nd.map_coordinates(PA, [yA, xA], order=order, mode='constant', cval=0.0)
            Bw = nd.map_coordinates(PB, [yB, xB], order=order, mode='constant', cval=0.0)

            RU, RV, WT = _measure_grid(Aw, Bw, W, R, nodes, sig2)
            ru, rv = _smooth_residual(RU, RV, WT, sg)
            if ru is None:
                continue

            cy_coord = (Y - 16.0) / 16.0
            cx_coord = (X - 16.0) / 16.0
            du = nd.map_coordinates(ru, [cy_coord, cx_coord], order=1, mode='nearest')
            dv = nd.map_coordinates(rv, [cy_coord, cx_coord], order=1, mode='nearest')

            U += du
            V += dv
            U = np.clip(U, -11.0, 11.0)
            V = np.clip(V, -11.0, 11.0)

    # Mean over the central 10x10 pixels (indices 59..68, centred between 63 and 64).
    u = float(np.mean(U[59:69, 59:69]))
    v = float(np.mean(V[59:69, 59:69]))

    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)
    return float(np.clip(u, -11.0, 11.0)), float(np.clip(v, -11.0, 11.0))
