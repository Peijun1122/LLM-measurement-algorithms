import numpy as np
from scipy import ndimage as nd

def _prep(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    H = R - nd.gaussian_filter(R, 4.0)
    D = nd.gaussian_filter(H, 0.7)
    return H, D

def _detect(D, H):
    med = np.median(D)
    sig = 1.4826 * np.median(np.abs(D - med)) + 1e-6
    for k in (3.2, 2.7, 2.2):
        M = (D == nd.maximum_filter(D, size=5, mode='nearest')) & (D > med + k*sig)
        M[:8, :] = M[-8:, :] = False
        M[:, :8] = M[:, -8:] = False
        ys, xs = np.nonzero(M)
        if len(xs) >= 6:
            break
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    amp = D[ys, xs]
    if len(xs) > 150:
        q = np.argsort(amp)[-150:]
        xs, ys, amp = xs[q], ys[q], amp[q]
    pos = np.empty((len(xs), 2), float)
    off = np.arange(-2, 3, dtype=float)
    OX, OY = np.meshgrid(off, off)
    for j, (x, y) in enumerate(zip(xs, ys)):
        p = D[y-2:y+3, x-2:x+3]
        base = np.median(np.r_[p[0], p[-1], p[1:-1, 0], p[1:-1, -1]])
        w = np.maximum(p - base, 0.0)
        s = w.sum()
        if s > 1e-9:
            dx = float((w * OX).sum() / s)
            dy = float((w * OY).sum() / s)
            dx = np.clip(dx, -1.2, 1.2)
            dy = np.clip(dy, -1.2, 1.2)
        else:
            dx = dy = 0.0
        pos[j] = (x + dx, y + dy)
    return pos, amp

def _p3(l, c, r):
    d = l - 2.0*c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5*(l-r)/d, -0.6, 0.6))

def _grid_field(DA, DB):
    cs = np.array([24., 44., 64., 84., 104.])
    U = np.zeros((5, 5)); V = np.zeros((5, 5))
    win = np.outer(np.hanning(32), np.hanning(32))
    for iy, cy in enumerate(cs):
        y0 = int(cy) - 16
        for ix, cx in enumerate(cs):
            x0 = int(cx) - 16
            a = DA[y0:y0+32, x0:x0+32]
            b = DB[y0:y0+32, x0:x0+32]
            a = (a - a.mean()) * win
            b = (b - b.mean()) * win
            C = np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
            j, i = np.unravel_index(np.argmax(C), C.shape)
            i0 = i - 32 if i > 16 else i
            j0 = j - 32 if j > 16 else j
            if abs(i0) > 9 or abs(j0) > 9:
                i0 = j0 = 0
            else:
                il = (i-1) % 32; ir = (i+1) % 32
                jl = (j-1) % 32; jr = (j+1) % 32
                sx = _p3(C[j, il], C[j, i], C[j, ir])
                sy = _p3(C[jl, i], C[j, i], C[jr, i])
                i0 += sx; j0 += sy
            U[iy, ix] = i0
            V[iy, ix] = j0
    return cs, U, V

def _interp_grid(cs, U, V, X, Y):
    tx = np.clip((X - cs[0]) / 20.0, 0.0, 4.0)
    ty = np.clip((Y - cs[0]) / 20.0, 0.0, 4.0)
    ix = np.minimum(tx.astype(int), 3); fx = tx - ix
    iy = np.minimum(ty.astype(int), 3); fy = ty - iy
    def bil(F):
        return ((1-fx)*(1-fy)*F[iy, ix] + fx*(1-fy)*F[iy, ix+1] +
                (1-fx)*fy*F[iy+1, ix] + fx*fy*F[iy+1, ix+1])
    return bil(U), bil(V)

def _phase_fallback(H):
    k = slice(32, 96)
    a = H[k, k]; b = H[k, k]
    # H is already background-subtracted; caller temporarily supplies two images
    return 0.0, 0.0

def _corr_fallback(HA, HB):
    sl = slice(32, 96)
    a = HA[sl, sl].copy(); b = HB[sl, sl].copy()
    w = np.outer(np.hanning(64), np.hanning(64))
    a = (a - a.mean()) * w; b = (b - b.mean()) * w
    C = np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    j, i = np.unravel_index(np.argmax(C), C.shape)
    dy = j - 64 if j > 32 else j
    dx = i - 64 if i > 32 else i
    if abs(dx) <= 10 and abs(dy) <= 10:
        il = (i-1) % 64; ir = (i+1) % 64
        jl = (j-1) % 64; jr = (j+1) % 64
        dx += _p3(C[j, il], C[j, i], C[j, ir])
        dy += _p3(C[jl, i], C[j, i], C[jr, i])
    return float(dx), float(dy)

def _fit_local(P, D, valid):
    if len(P) < 4:
        return None
    cx = cy = 63.5
    X = (P[:, 0] - cx) / 22.0
    Y = (P[:, 1] - cy) / 22.0
    r2 = X*X + Y*Y
    base = np.exp(-0.5 * r2 * 1.0**2) + 0.03
    base *= np.where(valid, 1.0, 0.0)
    # only particles within useful context
    base *= (X*X + Y*Y < 9.0)
    if np.count_nonzero(base > 0.05) < 4:
        return None

    use_quad = np.count_nonzero(base > 0.12) >= 12
    if use_quad:
        Phi = np.stack([np.ones_like(X), X, Y, X*X, X*Y, Y*Y], 1)
    else:
        Phi = np.stack([np.ones_like(X), X, Y], 1)
    pnum = Phi.shape[1]
    w = base.copy()
    coef_u = coef_v = None
    for it in range(4):
        A = Phi.T @ (Phi * w[:, None])
        reg = np.zeros((pnum, pnum))
        reg[0, 0] = 1e-8 * np.trace(A) + 1e-12
        if use_quad:
            for q in (3, 4, 5):
                reg[q, q] = 0.015 * np.trace(A) / pnum + 1e-10
        else:
            reg[1, 1] = reg[2, 2] = 1e-4 * np.trace(A) / 3 + 1e-12
        A = A + reg
        ru = D[:, 0] - Phi @ coef_u if coef_u is not None else None
        rv = D[:, 1] - Phi @ coef_v if coef_v is not None else None
        coef_u = np.linalg.solve(A, Phi.T @ (w * D[:, 0]))
        coef_v = np.linalg.solve(A, Phi.T @ (w * D[:, 1]))
        ru = D[:, 0] - Phi @ coef_u
        rv = D[:, 1] - Phi @ coef_v
        rr = np.sqrt(ru*ru + rv*rv)
        med = np.median(rr)
        sc = 1.4826 * np.median(np.abs(rr - med)) + 0.04
        cut = 4.0 * max(sc, 0.08)
        rob = np.where(rr < cut, (1.0 - (rr/cut)**2)**2, 0.0)
        w = base * np.maximum(rob, 0.01)
        if w.sum() < 1e-9:
            break
    if coef_u is None:
        return None
    u0 = float(coef_u[0]); v0 = float(coef_v[0])
    if use_quad:
        var10 = 8.25 / (22.0 * 22.0)
        u0 += float(coef_u[3] + coef_u[5]) * var10
        v0 += float(coef_v[3] + coef_v[5]) * var10
    if not (np.isfinite(u0) and np.isfinite(v0)):
        return None
    if abs(u0) > 12 or abs(v0) > 12:
        return None
    return u0, v0

def estimate(A, B, G):
    HA, DA = _prep(A, G)
    HB, DB = _prep(B, G)

    pa, aa = _detect(DA, HA)
    pb, ab = _detect(DB, HB)
    if len(pa) >= 5 and len(pb) >= 5:
        cs, GU, GV = _grid_field(DA, DB)
        up, vp = _interp_grid(cs, GU, GV, pa[:, 0], pa[:, 1])
        pred = pa + np.stack([up, vp], 1)

        dx = pred[:, 0:1] - pb[None, :, 0]
        dy = pred[:, 1:2] - pb[None, :, 1]
        dist2 = dx*dx + dy*dy
        an = np.argmin(dist2, axis=1)
        bn = np.argmin(dist2, axis=0)

        ma, mb = [], []
        for i in range(len(pa)):
            j = int(an[i])
            if bn[j] == i and dist2[i, j] < 9.0:
                ma.append(i); mb.append(j)
        if len(ma) >= 4:
            ma = np.array(ma); mb = np.array(mb)
            disp = pb[mb] - pa[ma]
            mid = 0.5 * (pb[mb] + pa[ma])
            out = _fit_local(mid, disp, np.ones(len(ma), bool))
            if out is not None:
                return out

    # symmetric low-level fallback when too few particles are usable
    return _corr_fallback(HA, HB)
