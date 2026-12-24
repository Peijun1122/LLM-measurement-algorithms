import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    P = nd.gaussian_filter(D, 0.70) - nd.gaussian_filter(D, 3.20)
    return P - float(np.median(P))


def _hann_window(n, size):
    h = np.hanning(size)
    w = np.zeros((n, n), float)
    k = (n - size) // 2
    w[k:k + size, k:k + size] = np.outer(h, h)
    return w


def _scale_data(PA, PB, w, FPB, FPB2):
    n = PA.shape[0]
    sw = float(w.sum()) + 1e-20
    wa = w * PA
    sa = float(wa.sum())
    sa2 = float((wa * PA).sum()) - sa * sa / sw

    fwa = np.fft.fft2(wa)
    fw = np.fft.fft2(w)

    Fnum = np.conj(fwa) * FPB
    Fsb = np.conj(fw) * FPB
    Fsb2 = np.conj(fw) * FPB2

    sab = np.fft.ifft2(Fnum).real
    sb = np.fft.ifft2(Fsb).real
    sb2 = np.fft.ifft2(Fsb2).real

    va = max(sa2, 1e-12 * max(float((wa * PA).sum()), 1.0))
    vbraw = sb2 - sb * sb / sw
    vb = np.maximum(vbraw, 1e-12 * np.maximum(sb2, 1.0))

    C = np.fft.fftshift((sab - sa * sb / sw) / np.sqrt(va * vb))
    data = {'Fnum': Fnum, 'Fsb': Fsb, 'Fsb2': Fsb2,
            'sa': sa, 'sw': sw, 'va': va}
    return C, data


def _peak(C, guess, rad, lim=10):
    n = C.shape[0]
    c = n // 2
    gx, gy = guess
    xlo = max(-lim, int(np.floor(gx)) - rad)
    xhi = min(lim, int(np.ceil(gx)) + rad)
    ylo = max(-lim, int(np.floor(gy)) - rad)
    yhi = min(lim, int(np.ceil(gy)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0.0, 0.0, -1.0, 1

    sub = C[c + ylo:c + yhi + 1, c + xlo:c + xhi + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    return (float(xlo + ii), float(ylo + jj),
            float(sub[jj, ii]), int(sub.size))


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


def _eval_fft(F, u, v, k, n):
    ey = np.exp((2j * np.pi / n) * k * v)
    ex = np.exp((2j * np.pi / n) * k * u)
    return float((ey @ F @ ex).real / (n * n))


def _corr_exact(data, u, v, k, n):
    sab = _eval_fft(data['Fnum'], u, v, k, n)
    sb = _eval_fft(data['Fsb'], u, v, k, n)
    sb2 = _eval_fft(data['Fsb2'], u, v, k, n)
    sw = data['sw']
    num = sab - data['sa'] * sb / sw
    vbraw = sb2 - sb * sb / sw
    vb = max(vbraw, 1e-12 * max(sb2, 1.0))
    if not np.isfinite(vb) or vb <= 0.0:
        return -2.0
    return float(num / np.sqrt(data['va'] * vb))


def _refine_exact(data, n, u0, v0):
    k = np.fft.fftfreq(n) * n
    u = float(np.clip(u0, -9.8, 9.8))
    v = float(np.clip(v0, -9.8, 9.8))

    for h in (0.50, 0.25, 0.125):
        for _ in range(2):
            cur = _corr_exact(data, u, v, k, n)
            offs = (-h, 0.0, h)
            vals = np.empty((3, 3), float)
            for iy, oy in enumerate(offs):
                for ix, ox in enumerate(offs):
                    if ix == 1 and iy == 1:
                        vals[iy, ix] = cur
                    else:
                        vals[iy, ix] = _corr_exact(
                            data, u + ox, v + oy, k, n)
            du, dv, ok = _qvertex(vals, h)
            if not ok:
                break
            if abs(du) + abs(dv) < 1e-4:
                break
            un = float(np.clip(u + du, -9.8, 9.8))
            vn = float(np.clip(v + dv, -9.8, 9.8))
            cn = _corr_exact(data, un, vn, k, n)
            if cn > cur + 1e-11:
                u, v = un, vn
            else:
                break

    return float(np.clip(u, -9.8, 9.8)), float(np.clip(v, -9.8, 9.8))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    PA = _prep(A, G)
    PB = _prep(B, G)

    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)

    scales = (48, 36, 26)
    wins = {S: _hann_window(n, S) for S in scales}
    surfs = {}
    datas = {}
    for S in scales:
        C, data = _scale_data(PA, PB, wins[S], FPB, FPB2)
        surfs[S] = C
        datas[S] = data

    def neff(S):
        w = wins[S]
        return float(w.sum() ** 2 / max((w * w).sum(), 1e-22))

    def score(cp, m, S):
        return cp - 1.5 * np.sqrt(2.0 * np.log(max(m, 2))) / np.sqrt(
            max(neff(S), 1.0))

    u48, v48, c48, m48 = _peak(surfs[48], (0.0, 0.0), 10)
    best_score = score(c48, m48, 48)
    best = (48, u48, v48)

    u36, v36, c36, m36 = _peak(surfs[36], (u48, v48), 4)
    sc36 = score(c36, m36, 36)
    if sc36 > best_score + 0.004:
        best_score, best = sc36, (36, u36, v36)

    u26, v26, c26, m26 = _peak(surfs[26], (u36, v36), 3)
    sc26 = score(c26, m26, 26)
    if sc26 > best_score + 0.004:
        best_score, best = sc26, (26, u26, v26)

    Sbest, ub, vb = best
    u_out, v_out = _refine_exact(datas[Sbest], n, ub, vb)

    if not (np.isfinite(u_out) and np.isfinite(v_out)):
        return 0.0, 0.0
    return float(np.clip(u_out, -9.8, 9.8)), float(np.clip(v_out, -9.8, 9.8))
