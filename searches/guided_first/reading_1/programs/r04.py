import numpy as np
from scipy import ndimage as nd

_C = 63.5
_D = 9
_M = 2 * _D + 1
_NFFT = 64


def _prep(X, G):
    R = np.asarray(X, float) - np.asarray(G, float)
    return nd.gaussian_filter(R, 0.75) - nd.gaussian_filter(R, 3.0)


def _sub(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _detect(F):
    med = float(np.median(F))
    sig = 1.4826 * float(np.median(np.abs(F - med))) + 1e-9
    mx = nd.maximum_filter(F, size=3, mode='nearest')
    ys, xs = np.where((F == mx) & (F > med + 2.8 * sig))
    if len(ys) == 0:
        return np.zeros((0, 5), float)
    dist = np.hypot(xs - _C, ys - _C)
    ok = (dist <= 39.0) & (ys >= 4) & (xs >= 4) & (ys < 124) & (xs < 124)
    ys, xs, dist = ys[ok], xs[ok], dist[ok]
    if len(ys) == 0:
        return np.zeros((0, 5), float)
    score = (F[ys, xs] - med) / sig
    order = np.argsort(dist + 0.15 * np.minimum(score, 12.0))
    order = order[:45]
    g = np.arange(-1, 2, dtype=float)
    gy, gx = np.meshgrid(g, g, indexing='ij')
    out = []
    for q in order:
        y, x = int(ys[q]), int(xs[q])
        peak = float(F[y, x])
        P = F[y - 1:y + 2, x - 1:x + 2]
        W = np.maximum(P - 0.05 * peak, 0.0)
        s = float(W.sum())
        if s <= 0.0:
            px, py = float(x), float(y)
        else:
            px = x + float((W * gx).sum() / s)
            py = y + float((W * gy).sum() / s)
        out.append((x, y, px, py, float(score[q])))
    return np.asarray(out, float)


def _grid_centres():
    out = []
    for oy in (-16, -8, 0, 8, 16):
        for ox in (-16, -8, 0, 8, 16):
            if ox * ox + oy * oy <= 20 * 20:
                x = 64 + ox
                y = 64 + oy
                out.append((x, y, float(x), float(y), 1.0))
    return np.asarray(out, float)


def _match_patch(FA, FB, cx, cy, w):
    h = w // 2
    s = w + 2 * _D
    y0 = cy - h - _D
    x0 = cx - h - _D
    if y0 < 0 or x0 < 0 or y0 + s > FA.shape[0] or x0 + s > FA.shape[1]:
        return None
    P = FA[cy - h:cy + h + 1, cx - h:cx + h + 1]
    S = FB[y0:y0 + s, x0:x0 + s]
    win = np.outer(np.hanning(w), np.hanning(w))
    sw = float(win.sum()) + 1e-12
    mu = float((P * win).sum() / sw)
    T = (P - mu) * win
    tn2 = float((T * T).sum())
    if tn2 <= 1e-12:
        return None

    sp = np.zeros((_NFFT, _NFFT), float)
    tp = np.zeros((_NFFT, _NFFT), float)
    sp[:s, :s] = S
    tp[:w, :w] = T
    C = np.fft.ifft2(np.fft.fft2(sp) * np.conj(np.fft.fft2(tp))).real
    num = C[:_M, :_M]

    I = np.pad(S, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    Q = np.pad(S * S, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sm = (I[w:w + _M, w:w + _M] - I[0:_M, w:w + _M]
          - I[w:w + _M, 0:_M] + I[0:_M, 0:_M])
    sq = (Q[w:w + _M, w:w + _M] - Q[0:_M, w:w + _M]
          - Q[w:w + _M, 0:_M] + Q[0:_M, 0:_M])
    var = sq - sm * sm / float(w * w)
    den = np.sqrt(tn2 * np.maximum(var, 1e-12)) + 1e-12
    N = num / den

    k, l = np.unravel_index(np.argmax(N), N.shape)
    if k <= 0 or l <= 0 or k >= _M - 1 or l >= _M - 1:
        return None
    c0 = float(N[k, l])
    yy, xx = np.mgrid[:_M, :_M]
    ring = N[(yy - k) ** 2 + (xx - l) ** 2 >= 4.0]
    if ring.size < 20:
        return None
    med = float(np.median(ring))
    mad = 1.4826 * float(np.median(np.abs(ring - med))) + 1e-6
    snr = (c0 - med) / mad
    if c0 < 0.12 or snr < 1.8:
        return None

    sx = _sub(N[k, l - 1], N[k, l], N[k, l + 1])
    sy = _sub(N[k - 1, l], N[k, l], N[k + 1, l])
    u = float(l - _D) + sx
    v = float(k - _D) + sy
    if abs(u) > 9.5 or abs(v) > 9.5:
        return None
    wt = max(c0 - med, 0.0) * min(snr, 8.0)
    if wt <= 0.0:
        return None
    return u, v, wt


def _fit_centre(obs):
    if len(obs) < 4:
        return None
    x = obs[:, 0]
    y = obs[:, 1]
    D = obs[:, 2:4]
    q = obs[:, 4]
    dx = x - _C
    dy = y - _C
    r2 = dx * dx + dy * dy
    sig = 20.0
    ww = q * np.exp(-r2 / (2.0 * sig * sig))
    if ww.sum() <= 1e-12:
        return None

    neff = float((ww.sum() ** 2) / (np.sum(ww * ww) + 1e-12))
    X = dx / 10.0
    Y = dy / 10.0

    if neff >= 11.0:
        Phi = np.column_stack((np.ones(len(x)), X, Y, X * X, Y * Y, X * Y))
        quad = True
    elif neff >= 3.5:
        Phi = np.column_stack((np.ones(len(x)), X, Y))
        quad = False
    else:
        sw = ww.sum() + 1e-12
        C0 = (ww[:, None] * D).sum(axis=0) / sw
        return float(C0[0]), float(C0[1])

    sw = ww.sum() + 1e-12
    if quad:
        reg = np.array([1e-9 * sw, 1e-5 * sw, 1e-5 * sw,
                        0.003 * sw, 0.003 * sw, 0.003 * sw])
    else:
        reg = np.array([1e-9 * sw, 1e-5 * sw, 1e-5 * sw])
    H = Phi.T @ (Phi * ww[:, None]) + np.diag(reg)
    try:
        C = np.linalg.solve(H, Phi.T @ (ww[:, None] * D))
    except np.linalg.LinAlgError:
        return None
    c0 = C[0].copy()
    if quad:
        c0 += 0.0825 * (C[3] + C[4])
    return float(c0[0]), float(c0[1])


def _direct(FA, FB):
    pts = _detect(FA)
    n_all = len(pts)
    area = np.pi * 38.0 * 38.0
    density = 100.0 * n_all / area
    if density < 0.7:
        w = 25
    elif density < 2.5:
        w = 21
    elif density < 6.0:
        w = 17
    else:
        w = 13
    if len(pts) < 14:
        pts = _grid_centres()
    elif len(pts) > 42:
        pts = pts[:42]

    obs = []
    for row in pts:
        cx, cy = int(row[0]), int(row[1])
        res = _match_patch(FA, FB, cx, cy, w)
        if res is not None:
            u, v, wt = res
            obs.append((row[2], row[3], u, v, wt))
    if len(obs) < 4:
        return None
    return _fit_centre(np.asarray(obs, float))


def _global_one(FA, FB):
    n = FA.shape[0]
    k = (n - 80) // 2
    a = FA[k:k + 80, k:k + 80]
    b = FB[k:k + 80, k:k + 80]
    w = np.outer(np.hanning(80), np.hanning(80))
    aa = (a - a.mean()) * w
    bb = (b - b.mean()) * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    mid = 40
    R = 10
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    rr, cc = mid - R + j, mid - R + i
    u = float(cc - mid)
    v = float(rr - mid)
    if 1 <= cc < 79:
        u += _sub(C[rr, cc - 1], C[rr, cc], C[rr, cc + 1])
    if 1 <= rr < 79:
        v += _sub(C[rr - 1, cc], C[rr, cc], C[rr + 1, cc])
    return float(u), float(v)


def _global_sym(FA, FB):
    a = _global_one(FA, FB)
    b = _global_one(FB, FA)
    return 0.5 * (a[0] - b[0]), 0.5 * (a[1] - b[1])


def estimate(A, B, G):
    FA = _prep(A, G)
    FB = _prep(B, G)
    ab = _direct(FA, FB)
    ba = _direct(FB, FA)
    if ab is None or ba is None:
        return _global_sym(FA, FB)
    return 0.5 * (ab[0] - ba[0]), 0.5 * (ab[1] - ba[1])
