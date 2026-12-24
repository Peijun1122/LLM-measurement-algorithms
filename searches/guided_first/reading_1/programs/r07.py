import numpy as np
from scipy import ndimage as nd
from scipy import signal

_C = 63.5


def _prep(X, G):
    R = np.asarray(X, float) - np.asarray(G, float)
    return nd.gaussian_filter(R, 0.70) - nd.gaussian_filter(R, 2.8)


def _p3(l, c, r):
    if c <= 1e-12:
        return 0.0
    if l > 0.02 and c > 0.02 and r > 0.02:
        l, c, r = np.log(l), np.log(c), np.log(r)
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _density(FA, FB):
    cnt = 0
    for F in (FA, FB):
        med = float(np.median(F))
        sig = 1.4826 * float(np.median(np.abs(F - med))) + 1e-9
        mx = nd.maximum_filter(F, size=3, mode='nearest')
        ys, xs = np.where((F == mx) & (F > med + 2.8 * sig))
        if len(ys):
            dd = (xs - _C) ** 2 + (ys - _C) ** 2
            cnt += int((dd < 43.0 * 43.0).sum())
    return 0.5 * cnt * 100.0 / (np.pi * 43.0 * 43.0)


def _ncc_shift(FA, FB, cy, cx, w, R=9):
    h = w // 2
    s = w + 2 * R
    y0 = cy - h - R
    x0 = cx - h - R
    n = FA.shape[0]
    if y0 < 0 or x0 < 0 or y0 + s > n or x0 + s > n:
        return None
    P = FA[cy - h:cy + h + 1, cx - h:cx + h + 1]
    T = P - float(P.mean())
    tn2 = float((T * T).sum())
    if tn2 <= 1e-10:
        return None

    B = FB[y0:y0 + s, x0:x0 + s]
    corr = signal.fftconvolve(B, T[::-1, ::-1], mode='valid')
    if corr.shape != (2 * R + 1, 2 * R + 1):
        return None

    I = np.zeros((s + 1, s + 1), float)
    Q = np.zeros((s + 1, s + 1), float)
    I[1:, 1:] = B.cumsum(0).cumsum(1)
    Q[1:, 1:] = (B * B).cumsum(0).cumsum(1)
    m = 2 * R + 1
    sm = (I[w:s + 1, w:s + 1] - I[0:m, w:s + 1]
          - I[w:s + 1, 0:m] + I[0:m, 0:m])
    sq = (Q[w:s + 1, w:s + 1] - Q[0:m, w:s + 1]
          - Q[w:s + 1, 0:m] + Q[0:m, 0:m])
    varB = sq - sm * sm / float(w * w)
    den = np.sqrt(tn2 * np.maximum(varB, 1e-12)) + 1e-12
    N = corr / den

    j, i = np.unravel_index(np.argmax(N), N.shape)
    if j <= 0 or i <= 0 or j >= 2 * R or i >= 2 * R:
        return None
    c0 = float(N[j, i])
    if c0 < 0.14:
        return None

    yy, xx = np.mgrid[:2 * R + 1, :2 * R + 1]
    ring = N[((yy - j) ** 2 + (xx - i) ** 2) >= 9.0]
    if ring.size < 8:
        return None
    med = float(np.median(ring))
    mad = 1.4826 * float(np.median(np.abs(ring - med))) + 1e-6
    snr = (c0 - med) / mad
    if snr < 1.5:
        return None

    N2 = N.copy()
    j0, j1 = max(0, j - 2), min(2 * R + 1, j + 3)
    i0, i1 = max(0, i - 2), min(2 * R + 1, i + 3)
    N2[j0:j1, i0:i1] = -1e9
    second = float(np.max(N2))
    uniq = max(0.18, 1.0 - max(second, 0.0) / max(c0, 1e-6))

    sx = _p3(N[j, i - 1], N[j, i], N[j, i + 1])
    sy = _p3(N[j - 1, i], N[j, i], N[j + 1, i])
    u = float(i - R) + sx
    v = float(j - R) + sy
    if abs(u) > 8.6 or abs(v) > 8.6:
        return None

    q = max(c0, 0.05) * min(1.0, snr / 4.0) * uniq
    return u, v, float(max(q, 0.01))


def _fit_centre(obs, sspace):
    if len(obs) < 3:
        return None
    O = np.asarray(obs, float)
    X = O[:, 0]
    Y = O[:, 1]
    D = O[:, 2:4]
    q = O[:, 4]
    r2 = X * X + Y * Y
    w0 = q * np.exp(-r2 / (2.0 * sspace * sspace))
    if w0.sum() <= 1e-12:
        return None

    xn = X / 10.0
    yn = Y / 10.0
    quad = len(O) >= 7
    if quad:
        Phi = np.column_stack([np.ones(len(X)), xn, yn,
                               xn * xn, yn * yn, xn * yn])
        regv = np.array([1e-9, 1e-5, 1e-5,
                         0.0035, 0.0035, 0.0035], float)
    else:
        Phi = np.column_stack([np.ones(len(X)), xn, yn])
        regv = np.array([1e-9, 1e-5, 1e-5], float)

    ww = w0.copy()
    C = None
    for it in range(3):
        sw = float(ww.sum()) + 1e-12
        H = Phi.T @ (Phi * ww[:, None]) + np.diag(regv * sw + 1e-12)
        b = Phi.T @ (ww[:, None] * D)
        try:
            C = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            C = np.linalg.lstsq(H, b, rcond=None)[0]
        if it == 2:
            break
        Rr = D - Phi @ C
        rn = np.hypot(Rr[:, 0], Rr[:, 1])
        sc = 1.4826 * float(np.median(rn))
        thr = max(1.4, 4.0 * sc)
        ww = w0 / (1.0 + (rn / thr) ** 2)

    if quad:
        qmean = 8.25 / 100.0
        u = C[0, 0] + qmean * (C[3, 0] + C[4, 0])
        v = C[0, 1] + qmean * (C[3, 1] + C[4, 1])
    else:
        u, v = C[0, 0], C[0, 1]
    return float(u), float(v)


def _grid_dir(FA, FB, w, offsets, sspace, quality=None):
    obs = []
    for oy in offsets:
        for ox in offsets:
            cy = 64 + int(oy)
            cx = 64 + int(ox)
            res = _ncc_shift(FA, FB, cy, cx, w)
            if res is None:
                continue
            u, v, wt = res
            if quality is not None:
                wt *= quality
            obs.append((cx - _C, cy - _C, u, v, wt))
    return obs


def _global_one(FA, FB):
    n = FA.shape[0]
    k = 16
    m = n - 32
    a = FA[k:k + m, k:k + m]
    b = FB[k:k + m, k:k + m]
    win = np.outer(np.hanning(m), np.hanning(m))
    aa = (a - a.mean()) * win
    bb = (b - b.mean()) * win
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    mid = m // 2
    R = 10
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = min(max(j, 1), 2 * R - 1)
    i = min(max(i, 1), 2 * R - 1)
    rr, cc = mid - R + j, mid - R + i
    u = float(cc - mid)
    v = float(rr - mid)
    if 1 <= cc < n - 1:
        u += _p3(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < n - 1:
        v += _p3(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def _global_sym(FA, FB):
    a = _global_one(FA, FB)
    b = _global_one(FB, FA)
    return 0.5 * (a[0] - b[0]), 0.5 * (a[1] - b[1])


def estimate(A, B, G):
    FA = _prep(A, G)
    FB = _prep(B, G)

    dens = _density(FA, FB)
    if dens < 1.2:
        w = 33
        offsets = (-24, -12, 0, 12, 24)
        sspace = 19.0
    elif dens < 3.0:
        w = 27
        offsets = (-20, -10, 0, 10, 20)
        sspace = 16.0
    elif dens < 6.0:
        w = 23
        offsets = (-16, -8, 0, 8, 16)
        sspace = 14.0
    elif dens < 9.0:
        w = 19
        offsets = (-16, -8, 0, 8, 16)
        sspace = 12.0
    else:
        w = 15
        offsets = (-12, -6, 0, 6, 12)
        sspace = 10.0

    ab = _grid_dir(FA, FB, w, offsets, sspace)
    ba = _grid_dir(FB, FA, w, offsets, sspace)

    if len(ab) >= 4 and len(ba) >= 4:
        r1 = _fit_centre(ab, sspace)
        r2 = _fit_centre(ba, sspace)
        if r1 is not None and r2 is not None:
            return 0.5 * (r1[0] - r2[0]), 0.5 * (r1[1] - r2[1])

    # Richer grid as a second chance if the small central grid had too few peaks.
    off2 = (-20, -10, 0, 10, 20)
    ab2 = _grid_dir(FA, FB, max(w, 21), off2, 16.0)
    ba2 = _grid_dir(FB, FA, max(w, 21), off2, 16.0)
    if len(ab2) >= 4 and len(ba2) >= 4:
        r1 = _fit_centre(ab2, 16.0)
        r2 = _fit_centre(ba2, 16.0)
        if r1 is not None and r2 is not None:
            return 0.5 * (r1[0] - r2[0]), 0.5 * (r1[1] - r2[1])

    return _global_sym(FA, FB)
