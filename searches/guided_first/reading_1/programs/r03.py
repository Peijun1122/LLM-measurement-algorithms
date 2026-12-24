import numpy as np
from scipy import ndimage as nd

_C = 63.5
_NFFT = 64
_OFF = np.arange(-30, 31, 10)


def _prep(X, G):
    R = np.asarray(X, float) - np.asarray(G, float)
    return nd.gaussian_filter(R, 0.75) - nd.gaussian_filter(R, 3.0)


def _sub(l, c, r):
    if c <= 1e-12:
        return 0.0
    if l > 1e-12 and r > 1e-12:
        l, c, r = np.log(l), np.log(c), np.log(r)
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _corr_vec(FA, FB, cy, cx, h, R, win):
    w = 2 * h + 1
    P = FA[cy - h:cy + h + 1, cx - h:cx + h + 1]
    Q = FB[cy - h:cy + h + 1, cx - h:cx + h + 1]
    sw = win.sum() + 1e-12
    a = (P - (P * win).sum() / sw) * win
    b = (Q - (Q * win).sum() / sw) * win
    den = np.sqrt((a * a).sum() * (b * b).sum())
    if not np.isfinite(den) or den < 1e-12:
        return 0.0, 0.0, 0.0

    ba = np.zeros((_NFFT, _NFFT), float)
    bb = np.zeros((_NFFT, _NFFT), float)
    ba[:w, :w] = a
    bb[:w, :w] = b
    fa = np.fft.fft2(ba)
    fb = np.fft.fft2(bb)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real) / den

    mid = _NFFT // 2
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    if j <= 0 or j >= 2 * R or i <= 0 or i >= 2 * R:
        return 0.0, 0.0, 0.0

    c0 = float(S[j, i])
    if c0 <= 0.0:
        return 0.0, 0.0, 0.0

    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    ring = S[(yy * yy + xx * xx) >= 9.0]
    med = float(np.median(ring))
    mad = 1.4826 * float(np.median(np.abs(ring - med))) + 1e-6
    snr = (c0 - med) / mad
    if snr < 2.0:
        return 0.0, 0.0, 0.0

    dx = _sub(S[j, i - 1], S[j, i], S[j, i + 1])
    dy = _sub(S[j - 1, i], S[j, i], S[j + 1, i])
    u = float(i - R) + dx
    v = float(j - R) + dy
    wt = min(snr - 2.0, 25.0) * max(c0, 0.005)
    return u, v, float(max(wt, 0.0))


def _global_corr(FA, FB):
    n = FA.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    a = (FA - FA.mean()) * w
    b = (FB - FB.mean()) * w
    den = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real) / den
    mid = n // 2
    R = 9
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = min(max(j, 1), 2 * R - 1)
    i = min(max(i, 1), 2 * R - 1)
    dx = _sub(S[j, i - 1], S[j, i], S[j, i + 1])
    dy = _sub(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(i - R) + dx, float(j - R) + dy


def _grid_corr(FA, FB, h, R):
    m = len(_OFF)
    u = np.zeros((m, m), float)
    v = np.zeros((m, m), float)
    wt = np.zeros((m, m), float)
    win = np.outer(np.hanning(2 * h + 1), np.hanning(2 * h + 1))
    for iy, oy in enumerate(_OFF):
        cy = 64 + int(oy)
        for ix, ox in enumerate(_OFF):
            cx = 64 + int(ox)
            du, dv, w = _corr_vec(FA, FB, cy, cx, h, R, win)
            u[iy, ix] = du
            v[iy, ix] = dv
            wt[iy, ix] = w
    return u, v, wt


def _smooth_grid(U, V, W, fbu, fbv):
    W = np.maximum(W, 0.0)
    if W.sum() < 1e-9:
        return np.full_like(U, fbu), np.full_like(V, fbv)
    num_u = nd.gaussian_filter(U * W, 0.7, mode='nearest')
    num_v = nd.gaussian_filter(V * W, 0.7, mode='nearest')
    den = nd.gaussian_filter(W, 0.7, mode='nearest')
    lim = 1e-6 * max(den.max(), 1e-9)
    good = den > lim
    Us = np.where(good, num_u / np.maximum(den, 1e-12), fbu)
    Vs = np.where(good, num_v / np.maximum(den, 1e-12), fbv)
    return np.clip(Us, -9.0, 9.0), np.clip(Vs, -9.0, 9.0)


def _dense(Ug, Vg, Y, X):
    y0 = 64.0 + _OFF[0]
    gx = (X - y0) / 10.0
    gy = (Y - y0) / 10.0
    u = nd.map_coordinates(Ug, [gy, gx], order=3, mode='nearest')
    v = nd.map_coordinates(Vg, [gy, gx], order=3, mode='nearest')
    return np.clip(u, -9.0, 9.0), np.clip(v, -9.0, 9.0)


def _fit_centre(U, V, W, fbu, fbv):
    m = len(_OFF)
    yy, xx = np.meshgrid(_OFF + 0.5, _OFF + 0.5, indexing='ij')
    X = xx.ravel()
    Y = yy.ravel()
    D = np.column_stack([U.ravel(), V.ravel()])
    wt = np.maximum(W.ravel(), 0.0)

    valid = wt > 1e-12
    if valid.sum() < 4:
        return fbu, fbv

    sp = np.exp(-(X * X + Y * Y) / (2.0 * 19.0 * 19.0))
    base = wt * sp
    if base.sum() < 1e-12:
        return fbu, fbv

    Xn, Yn = X / 10.0, Y / 10.0
    use_quad = valid.sum() >= 8
    if use_quad:
        Phi = np.column_stack([np.ones(len(X)), Xn, Yn,
                               Xn * Xn, Yn * Yn, Xn * Yn])
    else:
        Phi = np.column_stack([np.ones(len(X)), Xn, Yn])

    ww = base.copy()
    C = None
    for it in range(4):
        sw = ww.sum() + 1e-12
        H = Phi.T @ (Phi * ww[:, None])
        if use_quad:
            reg = np.array([1e-9, 1e-6 * sw, 1e-6 * sw,
                            2e-3 * sw, 2e-3 * sw, 2e-3 * sw])
        else:
            reg = np.array([1e-9, 1e-6 * sw, 1e-6 * sw])
        H += np.diag(reg)
        try:
            C = np.linalg.solve(H, Phi.T @ (ww[:, None] * D))
        except np.linalg.LinAlgError:
            return fbu, fbv
        if it == 3:
            break
        R = D - Phi @ C
        rn = np.hypot(R[:, 0], R[:, 1])
        sc = 1.4826 * float(np.median(rn[valid]))
        thr = max(0.60, 3.0 * sc)
        ww = base / (1.0 + (rn / thr) ** 2)

    if use_quad:
        # Mean of x^2/100 and y^2/100 over the central 10x10 pixels.
        q = 8.25 / 100.0
        u = C[0, 0] + q * (C[3, 0] + C[4, 0])
        v = C[0, 1] + q * (C[3, 1] + C[4, 1])
    else:
        u, v = C[0, 0], C[0, 1]
    return float(u), float(v)


def estimate(A, B, G):
    FA = _prep(A, G)
    FB = _prep(B, G)

    fbu, fbv = _global_corr(FA, FB)

    U1, V1, W1 = _grid_corr(FA, FB, 20, 9)
    us, vs = _smooth_grid(U1, V1, W1, fbu, fbv)

    Y, X = np.mgrid[:FA.shape[0], :FA.shape[1]].astype(float)
    ud, vd = _dense(us, vs, Y, X)

    # Symmetric midpoint warping keeps the estimator antisymmetric on exchange.
    Am = nd.map_coordinates(FA, [Y - 0.5 * vd, X - 0.5 * ud],
                            order=3, mode='nearest')
    Bm = nd.map_coordinates(FB, [Y + 0.5 * vd, X + 0.5 * ud],
                            order=3, mode='nearest')

    U2, V2, W2 = _grid_corr(Am, Bm, 14, 5)

    Ut = us + U2
    Vt = vs + V2
    Wt = W2.copy()
    miss = W2 <= 0.0
    Wt[miss] = 0.25 * W1[miss]

    if Wt.sum() <= 1e-12:
        return float(fbu), float(fbv)

    return _fit_centre(Ut, Vt, Wt, fbu, fbv)
