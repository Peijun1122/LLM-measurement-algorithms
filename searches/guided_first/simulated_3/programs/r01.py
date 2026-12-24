import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _detect(X, cx, cy, rad, cap):
    S = nd.gaussian_filter(X, 0.7)
    med = np.median(S)
    mad = np.median(np.abs(S - med))
    sig = 1.4826 * mad + 1e-6
    mx = nd.maximum_filter(S, size=3)
    mask = (S == mx) & (S > med + 2.5 * sig)
    yy, xx = np.nonzero(mask)
    keep = (yy >= 3) & (yy < 125) & (xx >= 3) & (xx < 125)
    yy, xx = yy[keep], xx[keep]
    if yy.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    d5 = np.arange(-2, 3)
    Y = yy[:, None, None] + d5[None, :, None]
    Xx = xx[:, None, None] + d5[None, None, :]
    P = S[Y, Xx]
    peak = P[:, 2, 2]
    w = np.maximum(P - 0.12 * peak[:, None, None], 0.0)
    sw = w.sum((1, 2)) + 1e-12
    offy = (w * d5[None, :, None]).sum((1, 2)) / sw
    offx = (w * d5[None, None, :]).sum((1, 2)) / sw

    px = xx + offx
    py = yy + offy
    q = np.maximum(peak / (sig + 1e-9), 0.0)

    rr = (px - cx) ** 2 + (py - cy) ** 2
    kk = rr <= rad * rad
    px, py, q = px[kk], py[kk], q[kk]
    if px.size > cap:
        order = np.argsort(q)[::-1][:cap]
        px, py, q = px[order], py[order], q[order]
    return px, py, q


def _grid(XA, XB):
    centers = np.array([24, 44, 64, 84, 104], dtype=int)
    win = np.hanning(48)
    W = np.outer(win, win)
    gc = np.empty((25, 2), dtype=float)
    gd = np.empty((25, 2), dtype=float)
    gq = np.empty(25, dtype=float)
    k = 0
    for cy in centers:
        for cx in centers:
            y0, x0 = cy - 24, cx - 24
            a = XA[y0:y0 + 48, x0:x0 + 48] * W
            b = XB[y0:y0 + 48, x0:x0 + 48] * W
            fa = np.fft.fft2(a)
            fb = np.fft.fft2(b)
            C = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)
            sub = C[12:37, 12:37]
            iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
            gy, gx = 12 + iy, 12 + ix
            pk = C[gy, gx]
            dx = _p3(C[gy, gx - 1], pk, C[gy, gx + 1])
            dy = _p3(C[gy - 1, gx], pk, C[gy + 1, gx])
            ratio = pk / (C.std() + 1e-9)
            gc[k] = (cx, cy)
            gd[k] = (gx - 24 + dx, gy - 24 + dy)
            gq[k] = max(ratio - 3.8, 0.0)
            k += 1
    if np.sum(gq) < 1e-8:
        gq[:] = 0.05
    return gc, gd, gq


def _interp(px, py, gc, gd, gq):
    dist2 = ((px[:, None] - gc[None, :, 0]) ** 2 +
             (py[:, None] - gc[None, :, 1]) ** 2)
    W = (gq[None, :] ** 2) * np.exp(-dist2 / (2.0 * 28.0 * 28.0))
    sw = np.maximum(W.sum(axis=1), 1e-12)
    u = (W * gd[None, :, 0]).sum(axis=1) / sw
    v = (W * gd[None, :, 1]).sum(axis=1) / sw
    return u, v


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    XA = A - G
    XB = B - G
    XA -= nd.gaussian_filter(XA, 4.0)
    XB -= nd.gaussian_filter(XB, 4.0)

    c0 = 63.5
    pxA, pyA, qA = _detect(XA, c0, c0, 52.0, 900)
    pxB, pyB, qB = _detect(XB, c0, c0, 62.0, 1050)
    gc, gd, gq = _grid(XA, XB)

    center = np.array([c0])
    if pxA.size < 4 or pxB.size < 4:
        u0, v0 = _interp(center, center, gc, gd, gq)
        return float(u0[0]), float(v0[0])

    pu, pv = _interp(pxA, pyA, gc, gd, gq)
    predx = pxA + pu
    predy = pyA + pv

    dx = predx[:, None] - pxB[None, :]
    dy = predy[:, None] - pyB[None, :]
    d2 = dx * dx + dy * dy
    jb = np.argmin(d2, axis=1)
    ib = np.argmin(d2, axis=0)
    ii = np.arange(pxA.size)
    tol = 2.3
    ok = (ib[jb] == ii) & (d2[ii, jb] < tol * tol)
    ia = ii[ok]
    jbidx = jb[ok]

    if ia.size < 6:
        u0, v0 = _interp(center, center, gc, gd, gq)
        return float(u0[0]), float(v0[0])

    du = pxB[jbidx] - pxA[ia]
    dv = pyB[jbidx] - pyA[ia]
    dist = np.sqrt(np.maximum(d2[ia, jbidx], 0.0))

    qq = np.sqrt(np.maximum(qA[ia], 1.0) * np.maximum(qB[jbidx], 1.0))
    qw = np.clip(qq / 8.0, 0.25, 2.5)
    mw = np.exp(-dist * dist / (2.0 * 0.9 * 0.9)) * qw

    xs = (pxA[ia] - c0) / 32.0
    ys = (pyA[ia] - c0) / 32.0
    Bm = np.stack([np.ones_like(xs), xs, ys,
                   xs * xs, xs * ys, ys * ys], axis=1)

    sp = np.exp(-((pxA[ia] - c0) ** 2 + (pyA[ia] - c0) ** 2) /
                (2.0 * 24.0 * 24.0))
    rp = np.hypot(du - pu[ia], dv - pv[ia])
    wbase = sp * mw / (1.0 + (rp / 1.5) ** 2)
    D = np.stack([du, dv], axis=1)

    def fit(weights):
        H = Bm.T @ (Bm * weights[:, None])
        H += np.eye(6) * (1e-6 * np.trace(H) + 1e-12)
        rhs = Bm.T @ (D * weights[:, None])
        return np.linalg.solve(H, rhs)

    if np.sum(wbase) < 1e-8:
        u0, v0 = _interp(center, center, gc, gd, gq)
        return float(u0[0]), float(v0[0])

    coef = fit(wbase)
    for _ in range(4):
        pr = Bm @ coef
        r = np.hypot(du - pr[:, 0], dv - pr[:, 1])
        scale = 1.4826 * np.median(r)
        srob = float(np.clip(3.0 * scale, 0.22, 1.0))
        rw = 1.0 / (1.0 + (r / srob) ** 2)
        wn = sp * mw * rw
        if wn.sum() < 1e-8:
            break
        coef = fit(wn)

    mean_x2 = 8.25 / (32.0 * 32.0)
    uout = coef[0, 0] + (coef[3, 0] + coef[5, 0]) * mean_x2
    vout = coef[0, 1] + (coef[3, 1] + coef[5, 1]) * mean_x2
    return float(np.clip(uout, -12.0, 12.0)), float(np.clip(vout, -12.0, 12.0))
