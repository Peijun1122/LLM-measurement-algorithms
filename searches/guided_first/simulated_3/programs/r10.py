import numpy as np
from scipy import ndimage as nd

L = 24.0
C0 = 63.5


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _basis(x, y):
    x2 = x * x
    y2 = y * y
    return np.stack([
        np.ones_like(x), x, y, x2, x * y, y2,
        x2 * x, x2 * y, x * y2, y2 * y
    ], axis=-1)


def _eval_field(coef, B):
    U = np.tensordot(B, coef[0], axes=([-1], [0]))
    V = np.tensordot(B, coef[1], axes=([-1], [0]))
    return U, V


def _prep(I, G):
    raw = np.asarray(I, float) - np.asarray(G, float)
    z = raw - nd.gaussian_filter(raw, 3.0, mode='nearest')
    neg = z[z < 0.0]
    if neg.size > 200:
        sig = -float(np.median(neg)) / 0.67448975
    else:
        med = float(np.median(z))
        sig = 1.4826 * float(np.median(np.abs(z - med)))
    sig = max(sig, 1e-6)
    p = np.maximum(z - 0.65 * sig, 0.0)
    return z, p, sig


def _coarse(pa, pb):
    n = pa.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    rr = (X - C0) ** 2 + (Y - C0) ** 2
    c = n // 2
    R = 10
    sa = np.percentile(pa, 99.7) + 1e-9
    sb = np.percentile(pb, 99.7) + 1e-9
    aa0 = pa / sa
    bb0 = pb / sb
    FB = np.fft.fft2(bb0 - bb0.mean())
    cand = [(0.0, 0.0)]

    for s in (12.0, 22.0, 40.0):
        w = np.exp(-rr / (2.0 * s * s))
        ma = float(np.sum(w * aa0) / (np.sum(w) + 1e-12))
        C = np.fft.fftshift(
            np.fft.ifft2(np.conj(np.fft.fft2((aa0 - ma) * w)) * FB).real
        )
        sub = C[c - R:c + R + 1, c - R:c + R + 1]
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        py, px = c - R + iy, c - R + ix
        dx, dy = float(ix - R), float(iy - R)
        if 0 < px < n - 1:
            dx += _p3(C[py, px - 1], C[py, px], C[py, px + 1])
        if 0 < py < n - 1:
            dy += _p3(C[py - 1, px], C[py, px], C[py + 1, px])
        if np.isfinite(dx) and np.isfinite(dy):
            cand.append((dx, dy))

    wt = np.exp(-rr / (2.0 * 16.0 * 16.0))
    sw = float(np.sum(wt)) + 1e-12
    best = (0.0, 0.0)
    best_score = -1e18
    for u, v in cand:
        if abs(u) > 10.5 or abs(v) > 10.5:
            continue
        bs = nd.map_coordinates(bb0, [Y + v, X + u], order=1, mode='nearest')
        da = aa0 - float(np.sum(wt * aa0) / sw)
        db = bs - float(np.sum(wt * bs) / sw)
        va = float(np.sum(wt * da * da))
        vb = float(np.sum(wt * db * db))
        if va > 1e-12 and vb > 1e-12:
            sc = float(np.sum(wt * da * db) / np.sqrt(va * vb))
            if np.isfinite(sc) and sc > best_score:
                best_score = sc
                best = (u, v)
    return best


def _fit_abs(pts, disp, qual):
    n = len(pts)
    if n < 3:
        return None
    k = 6 if n >= 8 else 3
    xn = (pts[:, 0] - C0) / L
    yn = (pts[:, 1] - C0) / L
    Bm = _basis(xn, yn)[:, :k]
    w0 = np.asarray(qual, float).copy()
    w0 = w0 / (np.max(w0) + 1e-12)
    w = w0.copy()
    coef = np.zeros((2, k), float)
    for it in range(4):
        H = Bm.T @ (Bm * w[:, None])
        rhs = Bm.T @ (w[:, None] * disp)
        tr = float(np.trace(H)) + 1e-12
        H += np.eye(k) * (1e-6 * tr + 1e-12)
        if k == 6:
            H[3, 3] += 3e-3 * tr
            H[4, 4] += 3e-3 * tr
            H[5, 5] += 3e-3 * tr
        try:
            sol = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(sol)):
            return None
        coef = sol.T
        if it < 3:
            pred = Bm @ sol
            res = np.hypot(disp[:, 0] - pred[:, 0], disp[:, 1] - pred[:, 1])
            sc = float(np.clip(1.4826 * np.median(res), 0.08, 1.5))
            w = w0 / (1.0 + (res / (1.8 * sc)) ** 2)
    out = np.zeros((2, 10), float)
    out[:, :k] = coef
    return out


def _block_init(pa, pb, u0, v0):
    W = 40
    win = np.outer(np.hanning(W), np.hanning(W))
    c = W // 2
    R = 10
    offs = (-32.0, -16.0, 0.0, 16.0, 32.0)
    pts = []
    vec = []
    qual = []

    for oy in offs:
        for ox in offs:
            cx = C0 + ox
            cy = C0 + oy
            x0 = int(round(cx - (W - 1) / 2.0))
            y0 = int(round(cy - (W - 1) / 2.0))
            if x0 < 0 or y0 < 0 or x0 + W > 128 or y0 + W > 128:
                continue
            A = pa[y0:y0 + W, x0:x0 + W]
            B = pb[y0:y0 + W, x0:x0 + W]
            aa = (A - A.mean()) * win
            bb = (B - B.mean()) * win
            ea = float(np.sum(aa * aa))
            eb = float(np.sum(bb * bb))
            if ea < 1e-12 or eb < 1e-12:
                continue
            C = np.fft.fftshift(
                np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
            ) / np.sqrt(ea * eb)
            sub = C[c - R:c + R + 1, c - R:c + R + 1]
            iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
            if iy <= 0 or ix <= 0 or iy >= 2 * R or ix >= 2 * R:
                continue
            py, px = c - R + iy, c - R + ix
            pk = float(C[py, px])
            med = float(np.median(C))
            mad = float(np.median(np.abs(C - med))) + 1e-8
            snr = (pk - med) / (1.4826 * mad)
            if pk < 0.020 or snr < 2.0:
                continue
            dx = float(ix - R)
            dy = float(iy - R)
            dx += _p3(C[py, px - 1], C[py, px], C[py, px + 1])
            dy += _p3(C[py - 1, px], C[py, px], C[py + 1, px])
            if not (np.isfinite(dx) and np.isfinite(dy)):
                continue
            if abs(dx) > 9.5 or abs(dy) > 9.5:
                continue
            pts.append((cx, cy))
            vec.append((dx, dy))
            qual.append(max(pk, 0.005) * min(snr, 12.0))

    fallback = np.zeros((2, 10), float)
    fallback[0, 0] = float(np.clip(u0, -10.0, 10.0))
    fallback[1, 0] = float(np.clip(v0, -10.0, 10.0))

    if len(pts) < 5:
        return fallback
    pts = np.asarray(pts, float)
    vec = np.asarray(vec, float)
    qual = np.asarray(qual, float)
    coef = _fit_abs(pts, vec, qual)
    if coef is None:
        return fallback

    test = np.array([[C0, C0], [40.0, C0], [87.0, C0],
                     [C0, 40.0], [C0, 87.0]], float)
    xn = (test[:, 0] - C0) / L
    yn = (test[:, 1] - C0) / L
    Bt = _basis(xn, yn)
    ut = Bt @ coef[0]
    vt = Bt @ coef[1]
    if (not np.all(np.isfinite(ut))) or (not np.all(np.isfinite(vt))):
        return fallback
    if np.max(np.hypot(ut, vt)) > 11.0:
        return fallback
    if abs(ut[0] - u0) + abs(vt[0] - v0) > 9.0:
        return fallback
    return coef


def _phase_update(za, zb, coef, FA, lam, sig_env, sm, k, lim,
                  ridge_cubic, Xg, Yg, Bgrid, syi, sxi, sB, FX, FY):
    U, V = _eval_field(coef, Bgrid)
    bw = nd.map_coordinates(zb, [Yg + V, Xg + U], order=3, mode='nearest')
    FB = np.fft.fft2(bw)

    data = []
    for th in np.arange(6) * (np.pi / 6.0):
        fcx = float(np.cos(th) / lam)
        fcy = float(np.sin(th) / lam)
        Hf = np.exp(
            -2.0 * np.pi * np.pi * sig_env * sig_env *
            ((FX - fcx) ** 2 + (FY - fcy) ** 2)
        )
        RA = np.fft.ifft2(FA * Hf)
        RB = np.fft.ifft2(FB * Hf)

        ar, ai = RA.real, RA.imag
        br, bi = RB.real, RB.imag
        qr = ar * br + ai * bi
        qi = ai * br - ar * bi
        qa = ar * ar + ai * ai
        qb = br * br + bi * bi

        if sm > 0.0:
            qrs = nd.gaussian_filter(qr, sm, mode='nearest')
            qis = nd.gaussian_filter(qi, sm, mode='nearest')
            qas = nd.gaussian_filter(qa, sm, mode='nearest')
            qbs = nd.gaussian_filter(qb, sm, mode='nearest')
        else:
            qrs, qis, qas, qbs = qr, qi, qa, qb

        mag = np.hypot(qrs, qis)
        coh = mag / (np.sqrt(np.maximum(qas * qbs, 0.0)) + 1e-15)
        coh = np.clip(coh, 0.0, 1.2)
        warr = mag * coh * coh
        ph = np.arctan2(qis, qrs) / (2.0 * np.pi)

        ws = warr[syi, sxi]
        ps = ph[syi, sxi]
        data.append((fcx, fcy, ws, ps))

    allw = np.concatenate([d[2] for d in data])
    if allw.size == 0:
        return coef
    wmax = float(np.percentile(allw, 99.5))
    if not np.isfinite(wmax) or wmax <= 0.0:
        return coef

    Js = []
    ys = []
    ws_list = []
    for fcx, fcy, ws, ps in data:
        sel = (
            np.isfinite(ps) & np.isfinite(ws) &
            (ws > 0.004 * wmax) & (np.abs(ps) < lim)
        )
        if int(np.sum(sel)) < 4:
            continue
        n = int(np.sum(sel))
        Bk = sB[sel, :k]
        J = np.empty((n, 2 * k), float)
        J[:, :k] = fcx * Bk
        J[:, k:] = fcy * Bk
        Js.append(J)
        ys.append(ps[sel])
        ws_list.append(np.clip(ws[sel] / wmax, 0.0, 4.0))

    if len(Js) == 0:
        return coef
    J = np.concatenate(Js, axis=0)
    y = np.concatenate(ys, axis=0)
    w = np.concatenate(ws_list, axis=0)
    dim = 2 * k
    if len(y) < 4 * dim:
        return coef

    sol = np.zeros(dim, float)
    wcur = w.copy()
    for it in range(4):
        H = J.T @ (J * wcur[:, None])
        rhs = J.T @ (wcur * y)
        tr = float(np.trace(H)) + 1e-15
        reg = 1e-5 * tr / float(dim) + 1e-15
        H += np.eye(dim) * reg
        if k == 10 and ridge_cubic > 0.0:
            idx = list(range(6, 10)) + list(range(k + 6, 2 * k))
            H[idx, idx] += ridge_cubic * tr / float(dim)
        try:
            sol = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return coef
        if not np.all(np.isfinite(sol)):
            return coef
        if it < 3:
            pred = J @ sol
            res = y - pred
            sc = float(np.clip(1.4826 * np.median(np.abs(res)), 0.006, 0.08))
            wcur = w / (1.0 + (res / (1.8 * sc)) ** 2)

    du = sB[:, :k] @ sol[:k]
    dv = sB[:, :k] @ sol[k:]
    mx = float(np.max(np.hypot(du, dv))) if len(du) else 0.0
    cen = float(np.hypot(sol[0], sol[k]))
    mmax = max(mx, cen * 1.5)
    if mmax > 3.0:
        fac = 3.0 / mmax
        sol *= fac

    out = coef.copy()
    out[0, :k] += sol[:k]
    out[1, :k] += sol[k:]
    if not np.all(np.isfinite(out)):
        return coef
    return out


def _align_loss(pa, pb, coef, Xg, Yg, Bgrid, cc):
    k0 = 16
    m = 96
    Xc = Xg[k0:k0 + m, k0:k0 + m]
    Yc = Yg[k0:k0 + m, k0:k0 + m]
    Bc = Bgrid[k0:k0 + m, k0:k0 + m]
    U, V = _eval_field(coef, Bc)
    xx = Xc + U
    yy = Yc + V
    valid = (
        (xx >= 0.0) & (xx <= 127.0) &
        (yy >= 0.0) & (yy <= 127.0)
    )
    bw = nd.map_coordinates(pb, [yy, xx], order=1, mode='nearest')
    aa = pa[k0:k0 + m, k0:k0 + m]
    rr = (Xc - C0) ** 2 + (Yc - C0) ** 2
    w = np.exp(-rr / (2.0 * 22.0 * 22.0)) * valid
    r = bw - aa
    return float(np.sum(w * np.log1p((r / cc) ** 2)))


def estimate(A, B, G):
    za, pa, sa = _prep(A, G)
    zb, pb, sb = _prep(B, G)

    scale = max(float(sa), float(sb), 1e-6)
    za = za / scale
    zb = zb / scale
    pa = pa / scale
    pb = pb / scale

    u0, v0 = _coarse(pa, pb)
    init = _block_init(pa, pb, u0, v0)
    coef = init.copy()

    Yg, Xg = np.mgrid[:128, :128].astype(float)
    Xn = (Xg - C0) / L
    Yn = (Yg - C0) / L
    Bgrid = _basis(Xn, Yn)

    sy, sx = np.mgrid[20:108:3, 20:108:3]
    sy = sy.ravel()
    sx = sx.ravel()
    keep = ((sx - C0) ** 2 + (sy - C0) ** 2) <= 42.0 * 42.0
    syi = sy[keep].astype(int)
    sxi = sx[keep].astype(int)
    sB = _basis((sxi.astype(float) - C0) / L,
                (syi.astype(float) - C0) / L)

    fy = np.fft.fftfreq(128)
    fx = np.fft.fftfreq(128)
    FX, FY = np.meshgrid(fx, fy)
    FA = np.fft.fft2(za)

    coef = _phase_update(
        za, zb, coef, FA, 15.0, 5.2, 2.4, 6, 0.32,
        0.0, Xg, Yg, Bgrid, syi, sxi, sB, FX, FY
    )
    coef = _phase_update(
        za, zb, coef, FA, 9.5, 3.5, 1.7, 6, 0.26,
        0.0, Xg, Yg, Bgrid, syi, sxi, sB, FX, FY
    )
    coef = _phase_update(
        za, zb, coef, FA, 6.5, 2.5, 1.25, 10, 0.22,
        0.003, Xg, Yg, Bgrid, syi, sxi, sB, FX, FY
    )

    # Guard by direct robust alignment loss; also consider the simple
    # global-correlation field as a safe candidate.
    const_coef = np.zeros((2, 10), float)
    const_coef[0, 0] = float(np.clip(u0, -10.0, 10.0))
    const_coef[1, 0] = float(np.clip(v0, -10.0, 10.0))

    cc = max(0.25 * float(np.percentile(pa, 99.0)), 0.05)
    l_init = _align_loss(pa, pb, init, Xg, Yg, Bgrid, cc)
    l_final = _align_loss(pa, pb, coef, Xg, Yg, Bgrid, cc)
    l_const = _align_loss(pa, pb, const_coef, Xg, Yg, Bgrid, cc)

    best = const_coef
    lb = l_const
    if np.isfinite(l_init) and l_init < lb:
        best, lb = init, l_init
    if np.isfinite(l_final) and l_final < lb:
        best, lb = coef, l_final

    Xc = Xg[59:69, 59:69]
    Yc = Yg[59:69, 59:69]
    Bc = _basis((Xc - C0) / L, (Yc - C0) / L)
    bm = np.mean(Bc, axis=(0, 1))
    u = float(np.dot(bm, best[0]))
    v = float(np.dot(bm, best[1]))

    if (not np.isfinite(u)) or (not np.isfinite(v)):
        u, v = float(u0), float(v0)
    if u * u + v * v > 14.0 * 14.0:
        u, v = float(u0), float(v0)

    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
