import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    P = nd.gaussian_filter(D, 0.55) - nd.gaussian_filter(D, 3.20)
    return P - float(np.median(P))


def _hann_window(n, size):
    h = np.hanning(size)
    w = np.zeros((n, n), float)
    k = (n - size) // 2
    w[k:k + size, k:k + size] = np.outer(h, h)
    return w


def _window_variance(size):
    h = np.hanning(size)
    x = np.arange(size, dtype=float) - (size - 1) / 2.0
    return float((h * x * x).sum() / max(h.sum(), 1e-20))


def _corr_surface(PA, PB, w, FPB, FPB2):
    n = PA.shape[0]
    sw = float(w.sum()) + 1e-20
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
    vb = np.maximum(sb2 - sb * sb / sw,
                    1e-12 * np.maximum(sb2, 1.0))
    return np.fft.fftshift(num / np.sqrt(va * vb))


def _subpix(C, j, i):
    n0, n1 = C.shape
    dx = dy = 0.0
    if 0 < i < n1 - 1:
        l, c, r = C[j, i - 1], C[j, i], C[j, i + 1]
        d = l - 2.0 * c + r
        if d < -1e-12:
            dx = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < j < n0 - 1:
        a, c, b = C[j - 1, i], C[j, i], C[j + 1, i]
        d = a - 2.0 * c + b
        if d < -1e-12:
            dy = float(np.clip(0.5 * (a - b) / d, -0.5, 0.5))
    return dx, dy


def _peak(C, guess=(0.0, 0.0), rad=10, lim=10):
    n = C.shape[0]
    c = n // 2
    gx, gy = guess
    xlo = max(-lim, int(np.floor(gx)) - rad)
    xhi = min(lim, int(np.ceil(gx)) + rad)
    ylo = max(-lim, int(np.floor(gy)) - rad)
    yhi = min(lim, int(np.ceil(gy)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0.0, 0.0, -1.0, 0.0, 1

    sub = C[c + ylo:c + yhi + 1, c + xlo:c + xhi + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    jabs = c + ylo + jj
    iabs = c + xlo + ii
    cp = float(sub[jj, ii])
    dx, dy = _subpix(C, jabs, iabs)

    sq = C[c - lim:c + lim + 1, c - lim:c + lim + 1]
    med = float(np.median(sq))
    mad = 1.4826 * float(np.median(np.abs(sq - med))) + 1e-6
    z = (cp - med) / mad
    if not np.isfinite(z):
        z = 0.0
    return (float(xlo + ii + dx), float(ylo + jj + dy),
            cp, float(z), int(sub.size))


def _qvertex(vals, h):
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


def _refine(PA, PBsp, n, S, u0, v0):
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    h1 = np.hanning(S)
    w = np.outer(h1, h1)
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    sw = float(w.sum()) + 1e-20
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 1e-18:
        return float(u0), float(v0)

    def corr_at(dx, dy):
        b = nd.map_coordinates(PBsp, [yy + dy, xx + dx],
                               order=3, mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-18:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    u = float(np.clip(u0, -10.0, 10.0))
    v = float(np.clip(v0, -10.0, 10.0))
    for h in (0.50, 0.25, 0.125):
        cur = corr_at(u, v)
        offs = (-h, 0.0, h)
        vals = np.empty((3, 3), float)
        for iy, oy in enumerate(offs):
            for ix, ox in enumerate(offs):
                if ix == 1 and iy == 1:
                    vals[iy, ix] = cur
                else:
                    vals[iy, ix] = corr_at(u + ox, v + oy)
        du, dv, ok = _qvertex(vals, h)
        if ok:
            un = float(np.clip(u + du, -9.8, 9.8))
            vn = float(np.clip(v + dv, -9.8, 9.8))
            if corr_at(un, vn) > cur + 1e-9:
                u, v = un, vn
    return float(np.clip(u, -9.8, 9.8)), float(np.clip(v, -9.8, 9.8))


def _count_particles(PA):
    med = float(np.median(PA))
    mad = 1.4826 * float(np.median(np.abs(PA - med))) + 1e-9
    Z = (PA - med) / mad
    mx = nd.maximum_filter(Z, size=3, mode='nearest')
    mask = (Z == mx) & (Z > 2.0)
    n = PA.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    n26 = int(np.sum(mask & (r2 <= 13.0 ** 2)))
    n20 = int(np.sum(mask & (r2 <= 10.0 ** 2)))
    return n26, n20


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    PA = _prep(A, G)
    PB = _prep(B, G)
    PBsp = nd.spline_filter(PB, order=3, mode='nearest')
    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)

    scales = (48, 36, 26, 20)
    wins = {S: _hann_window(n, S) for S in scales}
    vars_ = {S: _window_variance(S) for S in scales}
    n26, n20 = _count_particles(PA)

    def eval_scale(S, guess, rad):
        C = _corr_surface(PA, PB, wins[S], FPB, FPB2)
        u, v, cp, z, m = _peak(C, guess, rad=rad, lim=10)
        return {'S': S, 'var': vars_[S], 'u': u, 'v': v,
                'cp': cp, 'z': z, 'm': m}

    r48 = eval_scale(48, (0.0, 0.0), 10)
    if not (np.isfinite(r48['u']) and np.isfinite(r48['v'])):
        return 0.0, 0.0

    r36 = eval_scale(36, (r48['u'], r48['v']), 4)
    d36 = float(np.hypot(r36['u'] - r48['u'], r36['v'] - r48['v']))
    cred36 = bool(np.isfinite(r36['u']) and np.isfinite(r36['v']) and
                  r36['z'] > 3.2 and r36['cp'] > 0.020 and
                  r36['cp'] > 0.50 * max(r48['cp'], 0.01) and
                  d36 < 3.5 and abs(r36['u']) < 9.8 and
                  abs(r36['v']) < 9.8)

    g26 = (r36['u'], r36['v']) if cred36 else (r48['u'], r48['v'])
    r26 = eval_scale(26, g26, 3)
    d26 = float(np.hypot(r26['u'] - g26[0], r26['v'] - g26[1]))
    d26w = float(np.hypot(r26['u'] - r48['u'], r26['v'] - r48['v']))
    cred26 = bool(np.isfinite(r26['u']) and np.isfinite(r26['v']) and
                  r26['z'] > 4.4 and r26['cp'] > 0.045 and
                  r26['cp'] > 0.55 * max(r48['cp'], 0.01) and
                  d26 < 2.8 and d26w < 3.6 and n26 >= 4 and
                  abs(r26['u']) < 9.8 and abs(r26['v']) < 9.8)

    r20 = None
    cred20 = False
    if cred26:
        r20 = eval_scale(20, (r26['u'], r26['v']), 3)
        d20 = float(np.hypot(r20['u'] - r26['u'], r20['v'] - r26['v']))
        cred20 = bool(np.isfinite(r20['u']) and np.isfinite(r20['v']) and
                      r20['z'] > 5.8 and r20['cp'] > 0.085 and
                      r20['cp'] > 0.65 * max(r48['cp'], 0.01) and
                      d20 < 1.8 and n20 >= 5 and
                      abs(r20['u']) < 9.8 and abs(r20['v']) < 9.8)

    if cred20:
        chosen = r20
    elif cred26:
        chosen = r26
    elif cred36:
        chosen = r36
    else:
        chosen = r48

    u_ref, v_ref = _refine(PA, PBsp, n, chosen['S'],
                           chosen['u'], chosen['v'])
    if not (np.isfinite(u_ref) and np.isfinite(v_ref)):
        return 0.0, 0.0

    ans_u, ans_v = u_ref, v_ref
    if chosen['S'] in (20, 26) and r48['z'] > 3.0:
        den = float(r48['var'] - chosen['var'])
        if abs(den) > 1e-6:
            frac = (8.25 - chosen['var']) / den
            du = frac * (r48['u'] - u_ref)
            dv = frac * (r48['v'] - v_ref)
            du = float(np.clip(0.65 * du, -0.35, 0.35))
            dv = float(np.clip(0.65 * dv, -0.35, 0.35))
            if np.isfinite(du) and np.isfinite(dv):
                ans_u += du
                ans_v += dv

    if not (np.isfinite(ans_u) and np.isfinite(ans_v)):
        return 0.0, 0.0
    return (float(np.clip(ans_u, -9.8, 9.8)),
            float(np.clip(ans_v, -9.8, 9.8)))
