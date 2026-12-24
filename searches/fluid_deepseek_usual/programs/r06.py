import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

CEN = 63.5
S24 = 52
SZ = 24
R = 9
L = 2 * R + 1
RMAX = 8.15

_Y24, _X24 = np.mgrid[S24:S24 + SZ, S24:S24 + SZ].astype(float)
_YF = _Y24.ravel()
_XF = _X24.ravel()


def _parab(l, m, r):
    d = l - 2.0 * m + r
    good = d < -1e-12
    q = np.where(good, 0.5 * (l - r) / np.where(good, d, -1.0), 0.0)
    return np.clip(q, -0.6, 0.6)


def _box_sums(M, size):
    H = M.shape[0]
    cs = np.zeros((H + 1, H + 1), dtype=float)
    cs[1:, 1:] = M.cumsum(0).cumsum(1)
    K = H - size + 1
    return (cs[size:size + K, size:size + K]
            - cs[0:K, size:size + K]
            - cs[size:size + K, 0:K]
            + cs[0:K, 0:K])


def _grid_prior(a, b):
    # Overlapping FFT patches over the whole background-subtracted image;
    # robustly fit an affine centre velocity to the local patch vectors.
    n = 6
    w = 40
    cen = np.linspace(20.0, 108.0, n)
    lo = np.clip(np.rint(cen - w / 2.0).astype(int), 0, 128 - w)
    hw = 0.2 + 0.8 * np.hanning(w)
    win = np.outer(hw, hw)
    ws = float(win.sum())

    P = []
    Q = []
    for y0 in lo:
        for x0 in lo:
            p = a[y0:y0 + w, x0:x0 + w]
            q = b[y0:y0 + w, x0:x0 + w]
            p = (p - float((p * win).sum()) / ws) * win
            q = (q - float((q * win).sum()) / ws) * win
            P.append(p)
            Q.append(q)
    P = np.stack(P)
    Q = np.stack(Q)

    fp = np.fft.rfft2(P)
    fq = np.fft.rfft2(Q)
    c = np.fft.fftshift(np.fft.irfft2(np.conj(fp) * fq, s=(w, w)), axes=(1, 2))
    h = w // 2
    S = c[:, h - R:h + R + 1, h - R:h + R + 1]
    idx = S.reshape(len(S), -1).argmax(axis=1)
    pi = np.clip(idx // L, 1, L - 2)
    pj = np.clip(idx % L, 1, L - 2)
    ar = np.arange(len(S))
    m = S[ar, pi, pj]
    fx = _parab(S[ar, pi, pj - 1], m, S[ar, pi, pj + 1])
    fy = _parab(S[ar, pi - 1, pj], m, S[ar, pi + 1, pj])
    U = (pj - R + fx).reshape(n, n)
    V = (pi - R + fy).reshape(n, n)

    eP = np.einsum('kij,kij->k', P, P)
    eQ = np.einsum('kij,kij->k', Q, Q)
    qual = np.clip((m / np.sqrt(eP * eQ + 1e-12)).reshape(n, n), 0.02, 1.0)

    cc = lo + (w - 1) / 2.0
    YC, XC = np.meshgrid(cc, cc, indexing='ij')
    rr = (XC - CEN) ** 2 + (YC - CEN) ** 2
    base = (np.exp(-rr / (2.0 * 27.0 ** 2)) * (qual ** 2)).ravel()
    base = np.maximum(base, 1e-6)

    xr = ((XC - CEN) / 20.0).ravel()
    yr = ((YC - CEN) / 20.0).ravel()
    D = np.stack([np.ones(n * n), xr, yr], axis=1)
    uu = U.ravel()
    vv = V.ravel()

    ww = base.copy()
    bu = np.zeros(3)
    bv = np.zeros(3)
    for _ in range(5):
        sw = np.sqrt(ww)
        Dw = D * sw[:, None]
        H = Dw.T @ Dw + np.eye(3) * 1e-7
        bu = np.linalg.solve(H, Dw.T @ (uu * sw))
        bv = np.linalg.solve(H, Dw.T @ (vv * sw))
        ru = uu - D @ bu
        rv = vv - D @ bv
        res = np.hypot(ru, rv)
        ww = base / (1.0 + (res / 0.85) ** 2)

    p = np.array([bu[0], bu[1], bu[2], bv[0], bv[1], bv[2]], dtype=float)
    p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -12.0, 12.0)
    if not np.all(np.isfinite(p)):
        p = np.zeros(6)
    return p


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    a = A - G
    b = B - G

    bs = nd.spline_filter(b, order=3, mode='nearest')

    # ---- Wide-context robust affine registration (80x80, centre-weighted) ----
    L0, L1 = 24, 104
    Y80, X80 = np.mgrid[L0:L1, L0:L1].astype(float)
    xr = (X80 - CEN) / 20.0
    yr = (Y80 - CEN) / 20.0
    R80 = (X80 - CEN) ** 2 + (Y80 - CEN) ** 2
    Wlk = np.exp(-R80 / (2.0 * 18.0 ** 2))
    asub = a[L0:L1, L0:L1]
    ay, ax = np.gradient(asub)
    sw_lk = float(Wlk.sum())

    def affine_lk(p0):
        p = np.asarray(p0, float).copy()
        for _ in range(5):
            U = p[0] + p[1] * xr + p[2] * yr
            V = p[3] + p[4] * xr + p[5] * yr
            yy = Y80 + V
            xx = X80 + U
            bw = nd.map_coordinates(bs, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - asub
            ins = (yy >= 0) & (yy <= 127) & (xx >= 0) & (xx <= 127)
            sc = np.sqrt(float((Wlk * r * r).sum()) / sw_lk) + 1e-6
            w = (Wlk * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()

            gxr = gx.ravel()
            gyr = gy.ravel()
            xf = xr.ravel()
            yf = yr.ravel()
            J = np.stack([gxr, gxr * xf, gxr * yf,
                          gyr, gyr * xf, gyr * yf], axis=1)
            H = J.T @ (J * w[:, None])
            H += np.eye(6) * (2e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (w * r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -0.8, 0.8)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -1.5, 1.5)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1.5e-3:
                break
        return p

    p_grid = _grid_prior(a, b)
    p_trans = p_grid.copy()
    p_trans[[1, 2, 4, 5]] = 0.0
    starts = [p_grid, p_trans]

    Wcost = np.exp(-R80 / (2.0 * 14.0 ** 2))
    sc_a = np.sqrt(float((Wcost * asub * asub).sum()) /
                   float(Wcost.sum())) + 1e-6

    def cost(p):
        U = p[0] + p[1] * xr + p[2] * yr
        V = p[3] + p[4] * xr + p[5] * yr
        bw = nd.map_coordinates(bs, [Y80 + V, X80 + U], order=3,
                                mode='nearest', prefilter=False)
        r = bw - asub
        return float((Wcost * np.log1p((r / (2.0 * sc_a)) ** 2)).sum() /
                     float(Wcost.sum()))

    best_p = starts[0]
    best_c = cost(best_p)
    for st in starts[1:]:
        q = affine_lk(st)
        cq = cost(q)
        if cq < best_c:
            best_c = cq
            best_p = q
    u_prior = float(best_p[0])
    v_prior = float(best_p[3])

    # ---- Exact integer NCC table on the central 24x24 ----
    a24 = a[S24:S24 + SZ, S24:S24 + SZ]
    ac = a24 - a24.mean()
    acf = ac.ravel()
    sa = float(np.dot(acf, acf)) + 1e-12

    lo = S24 - R
    reg = b[lo:lo + SZ + 2 * R, lo:lo + SZ + 2 * R]
    win = sliding_window_view(reg, (SZ, SZ))
    num = np.tensordot(win, ac, axes=([2, 3], [0, 1]))
    s1 = _box_sums(reg, SZ)
    s2 = _box_sums(reg * reg, SZ)
    var = np.maximum(s2 - s1 * s1 / float(SZ * SZ), 0.0)
    tab = num / np.sqrt(sa * var + 1e-12)

    mx = nd.maximum_filter(tab, size=3, mode='nearest')
    ii, jj = np.nonzero((tab == mx) & (np.abs(tab) < 1e30))
    keep = (ii > 0) & (ii < L - 1) & (jj > 0) & (jj < L - 1)
    ii, jj = ii[keep], jj[keep]
    if len(ii) == 0:
        i0, j0 = np.unravel_index(np.argmax(tab), tab.shape)
        ii, jj = np.array([i0]), np.array([j0])
    order = np.argsort(-tab[ii, jj])

    cands = []

    def add_cand(u, v):
        if not (np.isfinite(u) and np.isfinite(v)):
            return
        r = float(np.hypot(u, v))
        if r > RMAX:
            u *= RMAX / r
            v *= RMAX / r
        for cu, cv in cands:
            if (cu - u) ** 2 + (cv - v) ** 2 < 0.40 ** 2:
                return
        cands.append((float(u), float(v)))

    add_cand(u_prior, v_prior)
    for q in order:
        i = int(ii[q])
        j = int(jj[q])
        if 0 < i < L - 1 and 0 < j < L - 1:
            du = float(_parab(tab[i, j - 1], tab[i, j], tab[i, j + 1]))
            dv = float(_parab(tab[i - 1, j], tab[i, j], tab[i + 1, j]))
        else:
            du = dv = 0.0
        add_cand(j - R + du, i - R + dv)
        if len(cands) >= 9:
            break
    add_cand(0.0, 0.0)
    if not cands:
        cands = [(0.0, 0.0)]

    # ---- Exact cubic-spline NCC, batched over candidates ----
    def exact(shifts):
        u = shifts[:, 0]
        v = shifts[:, 1]
        yy = _YF[None, :] + v[:, None]
        xx = _XF[None, :] + u[:, None]
        bp = nd.map_coordinates(bs, [yy, xx], order=3,
                                mode='nearest', prefilter=False)
        bp = bp - bp.mean(axis=1, keepdims=True)
        numx = bp @ acf
        s2b = np.einsum('ij,ij->i', bp, bp)
        val = numx / np.sqrt(sa * s2b + 1e-12)
        bad = (u * u + v * v) > (RMAX * RMAX + 1e-9)
        val[bad] = -2.0
        return val

    cur = np.asarray(cands, dtype=float)
    # Coordinate search in parallel for all candidate basins.
    for h, n in ((0.24, 5), (0.060, 5), (0.015, 5), (0.0038, 5)):
        offs = (np.arange(n, dtype=float) - (n - 1) / 2.0) * h
        oy, ox = np.meshgrid(offs, offs, indexing='ij')
        offs2 = np.stack([ox.ravel(), oy.ravel()], axis=1)
        K = len(cur)
        sh = cur[:, None, :] + offs2[None, :, :]
        sc = exact(sh.reshape(-1, 2)).reshape(K, -1)
        take = np.argmax(sc, axis=1)
        cur = sh[np.arange(K), take]

    # Final polish only around the global winner.
    sc_cur = exact(cur)
    best = cur[int(np.argmax(sc_cur))].copy()
    offs = (np.arange(7, dtype=float) - 3.0) * 0.0012
    oy, ox = np.meshgrid(offs, offs, indexing='ij')
    offs2 = np.stack([ox.ravel(), oy.ravel()], axis=1)
    sh = best[None, :] + offs2
    sc = exact(sh)
    best = sh[int(np.argmax(sc))]

    r = float(np.hypot(best[0], best[1]))
    if r > RMAX:
        best *= RMAX / r
    return float(best[0]), float(best[1])
