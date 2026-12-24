import numpy as np
from scipy import ndimage as nd

N = 128
NF = 64
C0 = 63.5

# Fixed 3x3 quadratic-fit inverse for sub-pixel peak location.
_coords3 = [(x, y) for y in (-1.0, 0.0, 1.0) for x in (-1.0, 0.0, 1.0)]
_B = np.array([[1.0, x, y, x * x, x * y, y * y] for x, y in _coords3])
_PINV = np.linalg.pinv(_B)
_WCACHE = {}


def _bp(X, G):
    d = np.asarray(X, float) - np.asarray(G, float)
    d = d - nd.gaussian_filter(d, 4.0)
    d = nd.gaussian_filter(d, 0.55)
    return d


def _win(W):
    if W in _WCACHE:
        return _WCACHE[W]
    a = 0.30
    u = np.linspace(0.0, 1.0, W)
    t = np.ones(W)
    m = u < a / 2.0
    r = u > 1.0 - a / 2.0
    t[m] = 0.5 * (1.0 + np.cos(np.pi * (2.0 * u[m] / a - 1.0)))
    ur = 1.0 - u[r]
    t[r] = 0.5 * (1.0 + np.cos(np.pi * (2.0 * ur / a - 1.0)))
    t = np.sqrt(np.clip(t, 0.0, 1.0))
    w = np.outer(t, t)
    w2 = w * w
    sw2 = float(w2.sum()) + 1e-12
    _WCACHE[W] = (w, w2, sw2)
    return _WCACHE[W]


def _corr(P, Q, W, R):
    w, w2, sw2 = _win(W)
    p = (P - float(np.sum(P * w2) / sw2)) * w
    q = (Q - float(np.sum(Q * w2) / sw2)) * w
    p /= (np.sqrt(np.sum(p * p)) + 1e-12)
    q /= (np.sqrt(np.sum(q * q)) + 1e-12)

    o = (NF - W) // 2
    ap = np.zeros((NF, NF), float)
    bp = np.zeros((NF, NF), float)
    ap[o:o + W, o:o + W] = p
    bp[o:o + W, o:o + W] = q
    fa = np.fft.rfft2(ap)
    fb = np.fft.rfft2(bp)
    C = np.fft.fftshift(np.fft.irfft2(np.conj(fa) * fb, s=(NF, NF)))

    c = NF // 2
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    k = int(np.argmax(sub))
    iy, ix = np.unravel_index(k, sub.shape)
    yy = c - R + iy
    xx = c - R + ix
    peak = float(C[yy, xx])
    qual = float((peak - C.mean()) / (C.std() + 1e-12))
    boundary = bool(iy == 0 or iy == 2 * R or ix == 0 or ix == 2 * R)

    dx = 0.0
    dy = 0.0
    patch = C[yy - 1:yy + 2, xx - 1:xx + 2]
    Z = np.log(patch) if float(patch.min()) > 1e-8 else patch
    co = _PINV @ Z.ravel()
    c1, c2, c3, c4, c5 = co[1], co[2], co[3], co[4], co[5]
    h00 = 2.0 * c3
    h01 = c4
    h11 = 2.0 * c5
    det = h00 * h11 - h01 * h01
    if h00 < -1e-10 and h11 < -1e-10 and det > 1e-12:
        dx = (-h11 * c1 + h01 * c2) / det
        dy = (h01 * c1 - h00 * c2) / det
        dx = float(np.clip(dx, -1.0, 1.0))
        dy = float(np.clip(dy, -1.0, 1.0))
    else:
        denx = C[yy, xx - 1] - 2.0 * peak + C[yy, xx + 1]
        deny = C[yy - 1, xx] - 2.0 * peak + C[yy + 1, xx]
        if abs(denx) > 1e-10:
            dx = float(np.clip(0.5 * (C[yy, xx - 1] - C[yy, xx + 1]) / denx, -0.9, 0.9))
        if abs(deny) > 1e-10:
            dy = float(np.clip(0.5 * (C[yy - 1, xx] - C[yy + 1, xx]) / deny, -0.9, 0.9))

    return (xx - c) + dx, (yy - c) + dy, qual, peak, boundary


def _piv_grid(A, B, offs, W, R):
    n = len(offs)
    u = np.zeros((n, n), float)
    v = np.zeros((n, n), float)
    q = np.zeros((n, n), float)
    pk = np.zeros((n, n), float)
    bd = np.ones((n, n), bool)
    h = W // 2
    for j, oy in enumerate(offs):
        cy = 64 + int(oy)
        y0 = cy - h
        for i, ox in enumerate(offs):
            cx = 64 + int(ox)
            x0 = cx - h
            dx, dy, qual, peak, b = _corr(
                A[y0:y0 + W, x0:x0 + W],
                B[y0:y0 + W, x0:x0 + W], W, R)
            u[j, i] = dx
            v[j, i] = dy
            q[j, i] = qual
            pk[j, i] = peak
            bd[j, i] = b
    return u, v, q, pk, bd


def _clean(u, v, q, ok):
    u = np.array(u, float, copy=True)
    v = np.array(v, float, copy=True)
    q = np.where(np.isfinite(q), q, 0.0)
    good = np.array(ok, bool) & np.isfinite(u) & np.isfinite(v)
    if not good.any():
        return np.zeros_like(u), np.zeros_like(v)
    orig = good.copy()
    n = u.shape[0]
    for _ in range(2 * n):
        if good.all():
            break
        upd = good.copy()
        for j, i in zip(*np.where(~good)):
            y0 = max(0, j - 1); y1 = min(n, j + 2)
            x0 = max(0, i - 1); x1 = min(n, i + 2)
            gg = good[y0:y1, x0:x1]
            if gg.any():
                ww = np.maximum(q[y0:y1, x0:x1][gg], 0.1)
                u[j, i] = float(np.sum(u[y0:y1, x0:x1][gg] * ww) / ww.sum())
                v[j, i] = float(np.sum(v[y0:y1, x0:x1][gg] * ww) / ww.sum())
                upd[j, i] = True
        good = upd
    if not good.all():
        ww = np.maximum(q[orig], 0.1)
        gu = float(np.sum(u[orig] * ww) / ww.sum())
        gv = float(np.sum(v[orig] * ww) / ww.sum())
        u[~good] = gu
        v[~good] = gv
    return u, v


def _expand(g, offs, mode='nearest', cval=0.0):
    offs = np.asarray(offs, float)
    sp = float(offs[1] - offs[0])
    first = C0 + offs[0]
    yy, xx = np.mgrid[0:N, 0:N].astype(float)
    iy = (yy - first) / sp
    ix = (xx - first) / sp
    return nd.map_coordinates(g, [iy, ix], order=1, mode=mode, cval=cval)


def _sample_nodes(field, offs):
    o = np.asarray(offs, float)
    oy, ox = np.meshgrid(o, o, indexing='ij')
    yy = C0 + oy
    xx = C0 + ox
    return nd.map_coordinates(field, [yy, xx], order=1, mode='nearest')


def _warp(B, U, V):
    yy, xx = np.mgrid[0:N, 0:N].astype(float)
    return nd.map_coordinates(B, [yy + V, xx + U], order=3, mode='nearest')


def _expand_residual(r, offs):
    p = np.zeros((r.shape[0] + 2, r.shape[1] + 2), float)
    p[1:-1, 1:-1] = r
    sp = float(offs[1] - offs[0])
    ext = [offs[0] - sp] + list(offs) + [offs[-1] + sp]
    return _expand(p, ext, mode='constant', cval=0.0)


def _refine(A, B, U, V, dens):
    if dens > 6.0:
        sig = 11.0
    elif dens > 2.5:
        sig = 13.0
    else:
        sig = 16.5

    y0, y1 = 24, 104
    Ac = A[y0:y1, y0:y1]
    Uc = U[y0:y1, y0:y1]
    Vc = V[y0:y1, y0:y1]
    cy, cx = np.mgrid[y0:y1, y0:y1].astype(float)
    ddx = cx - C0
    ddy = cy - C0
    xg = ddx / 10.0
    yg = ddy / 10.0
    w0 = np.exp(-(ddx * ddx + ddy * ddy) / (2.0 * sig * sig))
    w0 *= ((ddx * ddx + ddy * ddy) <= 36.0 * 36.0)
    w0 = w0.ravel()

    grad_y, grad_x = np.gradient(B)
    p = np.zeros(6, float)
    xgf = xg.ravel()
    ygf = yg.ravel()

    for _ in range(3):
        du = p[0] + p[1] * xg + p[2] * yg
        dv = p[3] + p[4] * xg + p[5] * yg
        xx = cx + Uc + du
        yy = cy + Vc + dv
        bw = nd.map_coordinates(B, [yy, xx], order=3, mode='nearest')
        e = bw - Ac
        med = float(np.median(e))
        mad = 1.4826 * float(np.median(np.abs(e - med))) + 1e-9
        sc = max(0.65, 2.0 * mad)
        wt = w0 / (1.0 + (e.ravel() / sc) ** 2)

        gx = nd.map_coordinates(grad_x, [yy, xx], order=1, mode='nearest').ravel()
        gy = nd.map_coordinates(grad_y, [yy, xx], order=1, mode='nearest').ravel()
        J = np.empty((gx.size, 6), float)
        J[:, 0] = gx
        J[:, 1] = gx * xgf
        J[:, 2] = gx * ygf
        J[:, 3] = gy
        J[:, 4] = gy * xgf
        J[:, 5] = gy * ygf
        H = J.T @ (J * wt[:, None])
        rhs = J.T @ (wt * (-e.ravel()))
        tr = (float(np.trace(H)) / 6.0) + 1e-9
        H += np.diag([1e-4 * tr, 0.04 * tr, 0.04 * tr,
                      1e-4 * tr, 0.04 * tr, 0.04 * tr])
        try:
            dp = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        dp[0] = np.clip(dp[0], -0.4, 0.4)
        dp[3] = np.clip(dp[3], -0.4, 0.4)
        dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.4, 0.4)
        p += dp
        p[0] = np.clip(p[0], -0.65, 0.65)
        p[3] = np.clip(p[3], -0.65, 0.65)
        p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -0.8, 0.8)
        if abs(dp[0]) + abs(dp[3]) < 1e-3:
            break
    return float(p[0]), float(p[3])


def estimate(A, B, G):
    A0 = _bp(A, G)
    B0 = _bp(B, G)
    sc = np.sqrt(0.5 * (float(np.mean(A0 * A0)) + float(np.mean(B0 * B0)))) + 1e-12
    A = A0 / sc
    B = B0 / sc

    med = float(np.median(A))
    mad = 1.4826 * float(np.median(np.abs(A - med))) + 1e-9
    mx = nd.maximum_filter(A, size=3)
    peaks = (A == mx) & (A > med + 3.2 * mad)
    dens = float(peaks.sum()) / (N * N / 100.0)

    # Pass 1: large search around the centre neighbourhood.
    offs1 = [-24, -12, 0, 12, 24]
    u1, v1, q1, pk1, bd1 = _piv_grid(A, B, offs1, 48, 9)
    ok1 = (~bd1) & (q1 > 2.0) & (pk1 > 0.025) & np.isfinite(u1) & np.isfinite(v1)
    u1, v1 = _clean(u1, v1, q1, ok1)

    U1 = _expand(u1, offs1)
    V1 = _expand(v1, offs1)
    B1 = _warp(B, U1, V1)

    # Pass 2: remove remaining residual displacements.
    r2u, r2v, q2, pk2, bd2 = _piv_grid(A, B1, offs1, 36, 5)
    ok2 = (~bd2) & (q2 > 2.0) & (pk2 > 0.02) & np.isfinite(r2u) & np.isfinite(r2v)
    r2u, r2v = _clean(r2u, r2v, q2, ok2)
    u2 = u1 + r2u
    v2 = v1 + r2v

    U2 = _expand(u2, offs1)
    V2 = _expand(v2, offs1)
    B2 = _warp(B, U2, V2)

    # Pass 3: adaptive fine grid near the centre.
    if dens > 6.0:
        offs3 = [-12, -6, 0, 6, 12]
        Wf = 24
    elif dens > 2.5:
        offs3 = [-12, -6, 0, 6, 12]
        Wf = 28
    else:
        offs3 = [-16, -8, 0, 8, 16]
        Wf = 32

    r3u, r3v, q3, pk3, bd3 = _piv_grid(A, B2, offs3, Wf, 4)
    ok3 = (~bd3) & (q3 > 1.8) & (pk3 > 0.02) & np.isfinite(r3u) & np.isfinite(r3v)
    r3u, r3v = _clean(r3u, r3v, q3, ok3)

    U = U2 + _expand_residual(r3u, offs3)
    V = V2 + _expand_residual(r3v, offs3)

    # Mean of the fine displacement field over the central 10 x 10 pixels.
    uavg = float(U[59:69, 59:69].mean())
    vavg = float(V[59:69, 59:69].mean())

    # Sub-pixel optical refinement of the centre value.
    ru, rv = _refine(A, B, U, V, dens)
    return float(uavg + np.clip(ru, -0.65, 0.65)), float(vavg + np.clip(rv, -0.65, 0.65))
