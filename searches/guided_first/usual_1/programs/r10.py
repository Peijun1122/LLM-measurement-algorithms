import numpy as np
from scipy import ndimage as nd


def _window(n, size):
    h = np.hanning(size)
    w = np.zeros((n, n), float)
    k = (n - size) // 2
    w[k:k + size, k:k + size] = np.outer(h, h)
    return w


def _prep(I, G):
    D = I - G
    P = nd.gaussian_filter(D, 0.68) - nd.gaussian_filter(D, 2.75)
    med = float(np.median(P))
    mad = 1.4826 * float(np.median(np.abs(P - med))) + 1e-9
    Q = (P - med) / mad
    # suppress isolated camera-side residuals without removing dim particles
    Q = np.clip(Q, -6.0, 16.0)
    return Q


def _corr_surface(PA, PB, w, FPB, FPB2):
    n = PA.shape[0]
    sw = float(w.sum())
    if sw <= 0:
        return np.zeros((n, n), float)

    wa = w * PA
    sa = float(wa.sum())
    sa2 = float((wa * PA).sum()) - sa * sa / sw

    fwa = np.fft.fft2(wa)
    fw = np.fft.fft2(w)

    sab = np.fft.ifft2(np.conj(fwa) * FPB).real
    sb = np.fft.ifft2(np.conj(fw) * FPB).real
    sb2 = np.fft.ifft2(np.conj(fw) * FPB2).real

    num = sab - sa * sb / sw
    va = max(sa2, 1e-12 * max(float((wa * PA).sum()), 1.0))
    vb = np.maximum(sb2 - sb * sb / sw, 1e-12 * np.maximum(sb2, 1.0))
    return np.fft.fftshift(num / np.sqrt(va * vb))


def _peak(C, lim=10):
    n = C.shape[0]
    c = n // 2
    sub = C[c - lim:c + lim + 1, c - lim:c + lim + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    cp = float(sub[jj, ii])
    med = float(np.median(sub))
    mad = 1.4826 * float(np.median(np.abs(sub - med))) + 1e-6
    z = (cp - med) / mad
    return float(ii - lim), float(jj - lim), cp, float(z)


def _count_peaks(P, c, size, thr=2.0):
    mx = nd.maximum_filter(P, size=3, mode='nearest')
    mask = (P == mx) & (P > thr)
    k = max(2, size // 2)
    x0 = max(0, int(round(c)) - k)
    x1 = min(P.shape[1], int(round(c)) + k + 1)
    y0 = max(0, int(round(c)) - k)
    y1 = min(P.shape[0], int(round(c)) + k + 1)
    return int(mask[y0:y1, x0:x1].sum())


def _quad_vertex(vals, h):
    offs = (-h, 0.0, h)
    oy, ox = np.meshgrid(offs, offs, indexing='ij')
    x = ox.ravel()
    y = oy.ravel()
    z = vals.ravel()
    M = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    try:
        coef, *_ = np.linalg.lstsq(M, z, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0, 0.0, False
    _, cx, cy, cxx, cxy, cyy = coef
    H = np.array([[2.0 * cxx, cxy], [cxy, 2.0 * cyy]], float)
    det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
    if det <= 1e-12 or H[0, 0] >= 0.0 or H[1, 1] >= 0.0:
        return 0.0, 0.0, False
    try:
        sol = np.linalg.solve(H, np.array([-cx, -cy]))
    except np.linalg.LinAlgError:
        return 0.0, 0.0, False
    return (float(np.clip(sol[0], -1.15 * h, 1.15 * h)),
            float(np.clip(sol[1], -1.15 * h, 1.15 * h)), True)


def _refine(PA, PBsp, n, S, u, v):
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    w = _window(n, S)[k:k + S, k:k + S]
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    sw = float(w.sum()) + 1e-12
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 1e-16:
        return u, v

    def corr_at(dx, dy):
        b = nd.map_coordinates(PBsp, [yy + dy, xx + dx], order=3,
                               mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-20:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    u = float(u)
    v = float(v)
    for h in (0.5, 0.25, 0.12):
        cur = corr_at(u, v)
        offs = (-h, 0.0, h)
        vals = np.empty((3, 3), float)
        for iy, oy in enumerate(offs):
            for ix, ox in enumerate(offs):
                vals[iy, ix] = corr_at(u + ox, v + oy)
        du, dv, ok = _quad_vertex(vals, h)
        if ok:
            un, vn = u + du, v + dv
            if corr_at(un, vn) > cur + 1e-7:
                u, v = un, vn
    return float(np.clip(u, -9.8, 9.8)), float(np.clip(v, -9.8, 9.8))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    PA = _prep(A, G)
    PB = _prep(B, G)

    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)

    scales = (46, 34, 24, 17)
    results = []
    for S in scales:
        w = _window(n, S)
        C = _corr_surface(PA, PB, w, FPB, FPB2)
        u, v, cp, z = _peak(C)
        npk = _count_peaks(PA, c, S, thr=2.0)
        results.append((S, u, v, cp, z, npk))

    chosen = results[0]
    for rec in results[1:]:
        S, u, v, cp, z, npk = rec
        if not (np.isfinite(cp) and np.isfinite(z)):
            continue
        if cp < 0.12 or z < 4.0:
            continue
        uu, vv, _, _, _, _ = chosen
        diff = float(np.hypot(u - uu, v - vv))

        accept = False
        if S == 34:
            accept = (diff <= 3.0) or (z > 5.0 and cp > 0.20 and npk >= 2)
        elif S == 24:
            if diff <= 1.2:
                accept = True
            elif npk >= 3 and z > 4.6 and cp > 0.18:
                accept = True
        else:  # S == 17
            if diff <= 0.75:
                accept = (z > 4.3 and cp > 0.15)
            elif npk >= 5 and z > 5.2 and cp > 0.22:
                accept = True

        if accept:
            chosen = rec

    S, u0, v0, cp, z, npk = chosen
    PBsp = nd.spline_filter(PB, order=3, mode='nearest')
    u, v = _refine(PA, PBsp, n, S, u0, v0)

    if not np.isfinite(u) or not np.isfinite(v):
        return 0.0, 0.0
    return float(np.clip(u, -9.8, 9.8)), float(np.clip(v, -9.8, 9.8))
