import numpy as np
from scipy import ndimage as nd


def _make_window(n, size):
    w = np.zeros((n, n), float)
    h = np.hanning(size)
    k = (n - size) // 2
    w[k:k + size, k:k + size] = np.outer(h, h)
    return w


def _corr_shift(PA, PB, w, FPB, FPB2):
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

    num = sab - (sa * sb) / sw
    va = max(sa2, 1e-12 * max(float((wa * PA).sum()), 1.0))
    vbraw = sb2 - (sb * sb) / sw
    vb = np.maximum(vbraw, 1e-12 * np.maximum(sb2, 1.0))

    C = num / np.sqrt(va * vb)
    return np.fft.fftshift(C)


def _peak(Cs, u0, v0, rad, lim=10):
    n = Cs.shape[0]
    c = n // 2
    xlo = max(-lim, int(np.floor(u0)) - rad)
    xhi = min(lim, int(np.ceil(u0)) + rad)
    ylo = max(-lim, int(np.floor(v0)) - rad)
    yhi = min(lim, int(np.ceil(v0)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0, 0, -1.0, 1

    sub = Cs[c + ylo:c + yhi + 1, c + xlo:c + xhi + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    return xlo + ii, ylo + jj, float(sub[jj, ii]), int(sub.size)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    def prep(I):
        D = I - G
        P = nd.gaussian_filter(D, 0.55) - nd.gaussian_filter(D, 3.2)
        return P - np.median(P)

    PA = prep(A)
    PB = prep(B)

    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)

    windows = {48: _make_window(n, 48),
               36: _make_window(n, 36),
               26: _make_window(n, 26)}

    surfaces = {}
    for s in (48, 36, 26):
        surfaces[s] = _corr_shift(PA, PB, windows[s], FPB, FPB2)

    u48, v48, c48, m48 = _peak(surfaces[48], 0, 0, 10)

    def neff(s):
        w = windows[s]
        return float(w.sum() ** 2 / max((w * w).sum(), 1e-20))

    def score(c, m, s):
        return c - 1.5 * np.sqrt(2.0 * np.log(max(m, 2))) / np.sqrt(max(neff(s), 1.0))

    sc48 = score(c48, m48, 48)
    best_score, bu, bv, bs = sc48, u48, v48, 48

    u36, v36, c36, m36 = _peak(surfaces[36], u48, v48, 4)
    sc36 = score(c36, m36, 36)
    if sc36 > best_score + 0.004:
        best_score, bu, bv, bs = sc36, u36, v36, 36

    u26, v26, c26, m26 = _peak(surfaces[26], u36, v36, 3)
    sc26 = score(c26, m26, 26)
    if sc26 > best_score + 0.004:
        best_score, bu, bv, bs = sc26, u26, v26, 26

    # Continuous refinement of the chosen weighted normalized correlation.
    S = bs
    wfull = windows[S]
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    w = wfull[k:k + S, k:k + S]
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)

    sw = float(w.sum())
    ma = float((w * a).sum() / sw)
    ac = a - ma
    va = float((w * ac * ac).sum())
    if va <= 0:
        return 0.0, 0.0

    PBsp = nd.spline_filter(PB, order=3)

    def corr_at(dx, dy):
        b = nd.map_coordinates(PBsp, [yy + dy, xx + dx], order=3,
                               mode='nearest', prefilter=False)
        mb = float((w * b).sum() / sw)
        bc = b - mb
        vb = float((w * bc * bc).sum())
        if vb <= 1e-20:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    def quadratic_vertex(u0, v0, h):
        offs = (-h, 0.0, h)
        vals = np.empty((3, 3), float)
        for iy in range(3):
            for ix in range(3):
                vals[iy, ix] = corr_at(u0 + offs[ix], v0 + offs[iy])
        oy, ox = np.meshgrid(offs, offs, indexing='ij')
        x = ox.ravel()
        y = oy.ravel()
        z = vals.ravel()
        M = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
        coef, *_ = np.linalg.lstsq(M, z, rcond=None)
        _, cx, cy, cxx, cxy, cyy = coef
        H = np.array([[2.0 * cxx, cxy], [cxy, 2.0 * cyy]])
        det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
        if det <= 1e-12 or H[0, 0] >= 0 or H[1, 1] >= 0:
            return 0.0, 0.0, False
        try:
            sol = np.linalg.solve(H, np.array([-cx, -cy]))
        except Exception:
            return 0.0, 0.0, False
        du = float(np.clip(sol[0], -1.15 * h, 1.15 * h))
        dv = float(np.clip(sol[1], -1.15 * h, 1.15 * h))
        return du, dv, True

    u = float(bu)
    v = float(bv)
    for h in (0.5, 0.25):
        ccur = corr_at(u, v)
        du, dv, ok = quadratic_vertex(u, v, h)
        if ok:
            un, vn = u + du, v + dv
            cn = corr_at(un, vn)
            if cn > ccur:
                u, v = un, vn

    u = float(np.clip(u, -10.0, 10.0))
    v = float(np.clip(v, -10.0, 10.0))
    return u, v
