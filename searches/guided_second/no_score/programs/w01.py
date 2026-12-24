import numpy as np
from scipy import ndimage as nd

_WINS = {}

def _win(w):
    if w not in _WINS:
        _WINS[w] = np.outer(np.hanning(w), np.hanning(w))
    return _WINS[w]

def _p3(l, m, r):
    if l > 0.0 and m > 0.0 and r > 0.0:
        ll, lm, lr = np.log(l), np.log(m), np.log(r)
        den = 2.0 * lm - ll - lr
        if den > 1e-10:
            return float(np.clip(0.5 * (lr - ll) / den, -0.5, 0.5))
    den = l + r - 2.0 * m
    if abs(den) > 1e-12 and den < 0.0:
        return float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
    return 0.0

def _corr(pa, pb, w, maxs):
    win = _win(w)
    sw = win.sum() + 1e-12
    ma = (pa * win).sum() / sw
    mb = (pb * win).sum() / sw
    a = (pa - ma) * win
    b = (pb - mb) * win
    na = np.sqrt((a * a).sum()) + 1e-12
    nb = np.sqrt((b * b).sum()) + 1e-12
    if na < 1e-8 or nb < 1e-8:
        return 0.0, 0.0, 0.0
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    ) / (na * nb)
    Cs = nd.gaussian_filter(C, 0.6, mode='wrap')
    c = w // 2
    sub = Cs[c - maxs:c + maxs + 1, c - maxs:c + maxs + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j = c - maxs + jj
    i = c - maxs + ii
    dx = float(i - c)
    dy = float(j - c)
    if 0 < i < w - 1:
        dx += _p3(C[j, i - 1], C[j, i], C[j, i + 1])
    if 0 < j < w - 1:
        dy += _p3(C[j - 1, i], C[j, i], C[j + 1, i])
    pk = float(C[j, i])
    return dx, dy, pk

def _prep(I, G):
    r = np.asarray(I, float) - np.asarray(G, float)
    a = nd.gaussian_filter(r, 0.7, mode='nearest')
    b = nd.gaussian_filter(r, 3.2, mode='nearest')
    return a - b

def _eval_field(U, off0, step, X, Y, c):
    gx = (X - c - off0) / float(step)
    gy = (Y - c - off0) / float(step)
    return nd.map_coordinates(U, [gy, gx], order=1, mode='nearest')

def _point(U, off0, step, dx, dy):
    ix = (dx - off0) / float(step)
    iy = (dy - off0) / float(step)
    return float(nd.map_coordinates(
        U, [np.array([iy]), np.array([ix])], order=1, mode='nearest'
    )[0])

def _warp(B0, U, V, off0, step, X, Y, c):
    Uf = _eval_field(U, off0, step, X, Y, c)
    Vf = _eval_field(V, off0, step, X, Y, c)
    return nd.map_coordinates(B0, [Y + Vf, X + Uf], order=3, mode='nearest')

def _lk_refine(A0, BW, c, sigma):
    H_img, W_img = A0.shape
    rad = int(np.ceil(3.1 * sigma)) + 2
    y0 = max(0, int(np.floor(c - rad)))
    y1 = min(H_img, int(np.ceil(c + rad)) + 1)
    x0 = max(0, int(np.floor(c - rad)))
    x1 = min(W_img, int(np.ceil(c + rad)) + 1)
    Yl, Xl = np.mgrid[y0:y1, x0:x1].astype(float)
    Areg = A0[y0:y1, x0:x1]
    w0 = np.exp(-((Xl - c) ** 2 + (Yl - c) ** 2) / (2.0 * sigma * sigma))
    xn = (Xl - c) / float(sigma)
    yn = (Yl - c) / float(sigma)
    gy_img, gx_img = np.gradient(BW)
    p = np.zeros(6, float)
    for _ in range(5):
        U = p[0] + p[1] * xn + p[2] * yn
        V = p[3] + p[4] * xn + p[5] * yn
        xx = Xl + U
        yy = Yl + V
        bw = nd.map_coordinates(BW, [yy, xx], order=3, mode='nearest')
        gx = nd.map_coordinates(gx_img, [yy, xx], order=1, mode='nearest')
        gy = nd.map_coordinates(gy_img, [yy, xx], order=1, mode='nearest')
        r = bw - Areg
        valid = (xx >= 0) & (xx <= W_img - 1) & (yy >= 0) & (yy <= H_img - 1)
        sel = valid & (w0 > 1e-3)
        if sel.sum() < 20:
            break
        absr = np.abs(r[sel])
        sc = 1.5 * float(np.percentile(absr, 60)) + 1e-9
        w = w0 * valid / (1.0 + (r / (2.5 * sc)) ** 2)
        J = np.stack(
            (gx, gx * xn, gx * yn, gy, gy * xn, gy * yn), axis=-1
        ).reshape(-1, 6)
        rr = r.ravel()
        ww = w.ravel()
        H = J.T @ (J * ww[:, None])
        b = J.T @ (ww * rr)
        tr = float(np.trace(H))
        if not np.isfinite(tr) or tr <= 0.0:
            break
        reg = np.diag([1e-4, 3e-3, 3e-3, 1e-4, 3e-3, 3e-3]) * tr
        H = H + reg
        try:
            dp = -np.linalg.solve(H, b)
        except Exception:
            break
        if not np.all(np.isfinite(dp)):
            break
        dp[0] = np.clip(dp[0], -0.75, 0.75)
        dp[3] = np.clip(dp[3], -0.75, 0.75)
        dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.35, 0.35)
        p += dp
        if abs(dp[0]) + abs(dp[3]) < 1e-4:
            break
    if not np.all(np.isfinite(p)):
        return 0.0, 0.0
    return float(p[0]), float(p[3])

def estimate(A, B, G):
    A0 = _prep(A, G)
    B0 = _prep(B, G)

    # Rough seeding density estimate for adaptive locality.
    med = float(np.median(A0))
    sig = 1.4826 * float(np.median(np.abs(A0 - med))) + 1e-12
    mx = nd.maximum_filter(A0, size=3, mode='nearest')
    peaks = int(np.count_nonzero((A0 == mx) & (A0 > med + 2.5 * sig)))
    dens = float(np.clip(100.0 * peaks / A0.size, 0.5, 15.0))

    if dens < 2.0:
        sp = 16
        w0, w1, w2 = 56, 40, 34
        s_lk = 14.0
    elif dens < 6.0:
        sp = 12
        w0, w1, w2 = 48, 34, 28
        s_lk = 11.0
    else:
        sp = 9
        w0, w1, w2 = 38, 28, 22
        s_lk = 8.5

    c = 63.5
    Y, X = np.mgrid[:128, :128].astype(float)

    # Coarse pass: 5x5 grid over central 64x64, no warping.
    off0 = [-32, -16, 0, 16, 32]
    U0 = np.zeros((5, 5), float)
    V0 = np.zeros((5, 5), float)
    for iy, dy in enumerate(off0):
        sy = 64 + dy - w0 // 2
        for ix, dx in enumerate(off0):
            sx = 64 + dx - w0 // 2
            pa = A0[sy:sy + w0, sx:sx + w0]
            pb = B0[sy:sy + w0, sx:sx + w0]
            du, dv, pk = _corr(pa, pb, w0, 10)
            if pk < 0.020:
                du = dv = 0.0
            du = float(np.clip(du, -8.5, 8.5))
            dv = float(np.clip(dv, -8.5, 8.5))
            U0[iy, ix] = du
            V0[iy, ix] = dv

    # First refinement pass with image deformation.
    offs = [-2 * sp, -sp, 0, sp, 2 * sp]
    BW1 = _warp(B0, U0, V0, -32, 16, X, Y, c)
    U1 = np.zeros((5, 5), float)
    V1 = np.zeros((5, 5), float)
    for iy, dy in enumerate(offs):
        sy = 64 + dy - w1 // 2
        for ix, dx in enumerate(offs):
            sx = 64 + dx - w1 // 2
            pu = _point(U0, -32, 16, dx, dy)
            pv = _point(V0, -32, 16, dx, dy)
            pa = A0[sy:sy + w1, sx:sx + w1]
            pb = BW1[sy:sy + w1, sx:sx + w1]
            du, dv, pk = _corr(pa, pb, w1, 8)
            mag = np.hypot(du, dv)
            if pk < 0.015 or (pk < 0.060 and mag > 2.2):
                du = dv = 0.0
            U1[iy, ix] = pu + du
            V1[iy, ix] = pv + dv

    # Second refinement pass with a smaller adaptive window.
    BW2 = _warp(B0, U1, V1, -2 * sp, sp, X, Y, c)
    U2 = np.zeros((5, 5), float)
    V2 = np.zeros((5, 5), float)
    pk_center = 0.0
    for iy, dy in enumerate(offs):
        sy = 64 + dy - w2 // 2
        for ix, dx in enumerate(offs):
            sx = 64 + dx - w2 // 2
            pu = _point(U1, -2 * sp, sp, dx, dy)
            pv = _point(V1, -2 * sp, sp, dx, dy)
            pa = A0[sy:sy + w2, sx:sx + w2]
            pb = BW2[sy:sy + w2, sx:sx + w2]
            du, dv, pk = _corr(pa, pb, w2, 4)
            mag = np.hypot(du, dv)
            if pk < 0.015 or (pk < 0.060 and mag > 1.2):
                du = dv = 0.0
            if dx == 0 and dy == 0:
                pk_center = pk
            U2[iy, ix] = pu + du
            V2[iy, ix] = pv + dv

    u_c = float(U2[2, 2])
    v_c = float(V2[2, 2])

    # Sub-pixel local affine refinement around the centre.
    u_corr = v_corr = 0.0
    if pk_center > 0.035:
        BW3 = _warp(B0, U2, V2, -2 * sp, sp, X, Y, c)
        lu, lv = _lk_refine(A0, BW3, c, s_lk)
        lm = np.hypot(lu, lv)
        if np.isfinite(lm) and lm < 0.95 and (pk_center > 0.070 or lm < 0.45):
            u_corr, v_corr = lu, lv

    return float(u_c + u_corr), float(v_c + v_corr)
