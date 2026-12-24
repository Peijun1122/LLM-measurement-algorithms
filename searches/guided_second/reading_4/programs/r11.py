import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.55, 0.55))


def _prep(I, G):
    H = np.asarray(I, float) - np.asarray(G, float)
    return (nd.gaussian_filter(H, 0.72, mode='nearest')
            - nd.gaussian_filter(H, 3.0, mode='nearest'))


def _initial(a, b):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = 63.5
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 30.0 ** 2))
    sw = float(w.sum()) + 1e-30
    aa = (a - float((w * a).sum()) / sw) * w
    bb = (b - float((w * b).sum()) / sw) * w
    if float((aa * aa).sum() + (bb * bb).sum()) <= 1e-16:
        return 0.0, 0.0
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    R = 10
    q = n // 2
    S = C[q - R:q + R + 1, q - R:q + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    dx = _p3(float(S[j, i - 1]), float(S[j, i]), float(S[j, i + 1])) if 0 < i < 2 * R else 0.0
    dy = _p3(float(S[j - 1, i]), float(S[j, i]), float(S[j + 1, i])) if 0 < j < 2 * R else 0.0
    return (float(np.clip(i - R + dx, -10.0, 10.0)),
            float(np.clip(j - R + dy, -10.0, 10.0)))


def _fit_res(x, y, us, vs, base, W):
    outu = np.zeros(6)
    outv = np.zeros(6)
    if len(x) == 0:
        return outu, outv
    good = base > 1e-12
    if np.count_nonzero(good) == 0:
        return outu, outv
    x, y, us, vs, base = x[good], y[good], us[good], vs[good], base[good]
    n = len(x)
    delta = (W * W - 1.0) / 1200.0
    D = np.column_stack([np.ones(n), x, y, x * x + delta, x * y, y * y + delta])
    if n >= 8:
        idx = [0, 1, 2, 3, 4, 5]
    elif n >= 4:
        idx = [0, 1, 2]
    else:
        idx = [0]
    Ds = D[:, idx]
    k = Ds.shape[1]
    w = base / (float(np.max(base)) + 1e-30)
    cu = np.zeros(k)
    cv = np.zeros(k)
    for it in range(3):
        H = Ds.T @ (Ds * w[:, None])
        tr = max(float(np.trace(H)), 1e-12)
        H += np.eye(k) * (1e-5 * tr / k + 1e-12)
        rhs = Ds.T @ (w[:, None] * np.column_stack([us, vs]))
        try:
            cf = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            cf = np.linalg.lstsq(H, rhs, rcond=None)[0]
        cu, cv = cf[:, 0], cf[:, 1]
        if it < 2 and n > k:
            res = np.hypot(us - Ds @ cu, vs - Ds @ cv)
            delta_r = max(0.45, 2.5 * float(np.median(res)))
            w = (base / (float(np.max(base)) + 1e-30)) * np.minimum(
                1.0, delta_r / (res + 1e-9)
            )
    for j, ci in enumerate(idx):
        outu[ci] = cu[j]
        outv[ci] = cv[j]
    return outu, outv


def _measure(Aw, Bw, W, R, sig2, sigma_px, offsets):
    I = Aw.shape[0]
    h = W // 2
    L = W + 2 * R
    S = 2 * R + 1
    N2 = float(W * W)
    reg = 0.12 * N2 * sig2 + 1e-9

    ma = nd.uniform_filter(Aw, W, mode='nearest')
    va = np.maximum(nd.uniform_filter(Aw * Aw, W, mode='nearest') - ma * ma, 0.0) * N2
    mb = nd.uniform_filter(Bw, W, mode='nearest')
    vb = np.maximum(nd.uniform_filter(Bw * Bw, W, mode='nearest') - mb * mb, 0.0) * N2

    xs, ys, us, vs, ws = [], [], [], [], []
    for oy in offsets:
        for ox in offsets:
            cy = int(round(63.5 + oy))
            cx = int(round(63.5 + ox))
            sy = cy - h - R
            sx = cx - h - R
            if sy < 0 or sx < 0 or sy + L > I or sx + L > I:
                continue
            TA = Aw[cy - h:cy + h + 1, cx - h:cx + h + 1]
            TB = Bw[cy - h:cy + h + 1, cx - h:cx + h + 1]
            tA = TA - TA.mean()
            tB = TB - TB.mean()
            saA = float(np.sum(tA * tA))
            saB = float(np.sum(tB * tB))
            if saA <= 1e-12 or saB <= 1e-12:
                continue
            QA = Aw[sy:sy + L, sx:sx + L]
            QB = Bw[sy:sy + L, sx:sx + L]
            numF = np.tensordot(sliding_window_view(QB, (W, W)), tA,
                                axes=([2, 3], [0, 1]))
            numR = np.tensordot(sliding_window_view(QA, (W, W)), tB,
                                axes=([2, 3], [0, 1]))
            vBs = vb[cy - R:cy + R + 1, cx - R:cx + R + 1]
            vAs = va[cy - R:cy + R + 1, cx - R:cx + R + 1]
            CF = numF / (np.sqrt((saA + reg) * (vBs + reg)) + 1e-12)
            CR = numR / (np.sqrt((saB + reg) * (vAs + reg)) + 1e-12)
            C = CF + CR[::-1, ::-1]
            j, i = np.unravel_index(np.argmax(C), C.shape)
            pk = float(C[j, i])
            qv = pk - float(np.median(C))
            if qv < 0.14:
                continue
            edge = (j == 0 or j == S - 1 or i == 0 or i == S - 1)
            if edge:
                dx = dy = 0.0
            else:
                dx = _p3(float(C[j, i - 1]), pk, float(C[j, i + 1]))
                dy = _p3(float(C[j - 1, i]), pk, float(C[j + 1, i]))
            u = float(i - R + dx)
            v = float(j - R + dy)
            s4A = float(np.sum((tA * tA) ** 2))
            s4B = float(np.sum((tB * tB) ** 2))
            neA = saA * saA / (s4A + 1e-20)
            neB = saB * saB / (s4B + 1e-20)
            nf = float(np.clip(min(neA, neB) / 18.0, 0.12, 2.5))
            rr2 = (cx - 63.5) ** 2 + (cy - 63.5) ** 2
            spatial = float(np.exp(-rr2 / (2.0 * sigma_px * sigma_px)))
            wt = qv * qv * nf * spatial
            if edge:
                wt *= 0.25
            if not np.isfinite(wt) or wt <= 0.0:
                continue
            xs.append((cx - 63.5) / 10.0)
            ys.append((cy - 63.5) / 10.0)
            us.append(u)
            vs.append(v)
            ws.append(wt)
    if not xs:
        return (np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0))
    return (np.asarray(xs), np.asarray(ys), np.asarray(us),
            np.asarray(vs), np.asarray(ws))


def _cgauss(z, s):
    return (nd.gaussian_filter(z.real, s, mode='nearest')
            + 1j * nd.gaussian_filter(z.imag, s, mode='nearest'))


def _gabor_residual(Aw, Bw, sigma_s):
    n = Aw.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    Aw = np.maximum(Aw, 0.0)
    Bw = np.maximum(Bw, 0.0)

    mags = ((0.55, 2.25), (0.95, 1.70))
    angs = (0.0, 0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi)
    terms = []

    for km, sf in mags:
        for th in angs:
            kx = km * np.cos(th)
            ky = km * np.sin(th)
            ph = kx * X + ky * Y
            ep = np.exp(1j * ph)
            en = np.conj(ep)
            RA = _cgauss(Aw * en, sf) * ep
            RB = _cgauss(Bw * en, sf) * ep
            Z = _cgauss(RB * np.conj(RA), sigma_s)
            M = nd.gaussian_filter(np.abs(RB) * np.abs(RA), sigma_s, mode='nearest')
            mag = np.abs(Z)
            sc = float(np.percentile(mag, 98.0)) + 1e-12
            coh = np.clip(mag / (M + 1e-12), 0.0, 1.0)
            amp = np.clip(mag / sc, 0.0, 1.5)
            w0 = (coh * coh * amp).astype(np.float32)
            terms.append((kx, ky, np.angle(Z).astype(np.float32), w0))

    u = np.zeros((n, n), np.float32)
    v = np.zeros((n, n), np.float32)
    pi = np.float32(np.pi)
    twopi = np.float32(2.0 * np.pi)

    for _ in range(3):
        Hxx = np.zeros((n, n), np.float32)
        Hxy = np.zeros((n, n), np.float32)
        Hyy = np.zeros((n, n), np.float32)
        bx = np.zeros((n, n), np.float32)
        by = np.zeros((n, n), np.float32)
        for kx, ky, az, w0 in terms:
            r = (az + np.float32(kx) * u + np.float32(ky) * v + pi) % twopi - pi
            wk = w0 * np.maximum(np.cos(r), np.float32(0.20))
            Hxx += wk * np.float32(kx * kx)
            Hxy += wk * np.float32(kx * ky)
            Hyy += wk * np.float32(ky * ky)
            bx += wk * (-r) * np.float32(kx)
            by += wk * (-r) * np.float32(ky)
        tr = Hxx + Hyy
        det = Hxx * Hyy - Hxy * Hxy
        ok = det > (0.02 * tr * tr + 1e-10)
        dd = np.where(ok, det, 1.0)
        du = np.where(ok, (Hyy * bx - Hxy * by) / dd, 0.0)
        dv = np.where(ok, (Hxx * by - Hxy * bx) / dd, 0.0)
        du = np.clip(du, -0.8, 0.8)
        dv = np.clip(dv, -0.8, 0.8)
        u += du
        v += dv
        u = np.clip(u, -3.5, 3.5)
        v = np.clip(v, -3.5, 3.5)

    Hxx = np.zeros((n, n), np.float32)
    Hxy = np.zeros((n, n), np.float32)
    Hyy = np.zeros((n, n), np.float32)
    num = np.zeros((n, n), np.float32)
    den = np.zeros((n, n), np.float32)
    for kx, ky, az, w0 in terms:
        r = (az + np.float32(kx) * u + np.float32(ky) * v + pi) % twopi - pi
        Hxx += w0 * np.float32(kx * kx)
        Hxy += w0 * np.float32(kx * ky)
        Hyy += w0 * np.float32(ky * ky)
        num += w0 * np.cos(r)
        den += w0
    tr = Hxx + Hyy
    det = np.maximum(Hxx * Hyy - Hxy * Hxy, 0.0)
    valid = det > (0.01 * tr * tr + 1e-10)
    fit = np.clip(num / (den + 1e-12), 0.0, 1.0)
    q = np.where(valid, np.sqrt(det) * fit * fit, 0.0)

    sl = slice(59, 69)
    ws = q[sl, sl].astype(float)
    qs = float(ws.sum())
    if qs <= 1e-9:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    gu = float(np.sum(ws * u[sl, sl]) / qs)
    gv = float(np.sum(ws * v[sl, sl]) / qs)
    rho = float(np.sum(ws * fit[sl, sl]) / qs)
    qavg = qs / 100.0
    if not (np.isfinite(gu) and np.isfinite(gv) and np.isfinite(rho)):
        return 0.0, 0.0, 0.0, 0.0, 0.0
    return gu, gv, rho, qavg, 1.0


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    DA = _prep(A, G)
    DB = _prep(B, G)
    vals = np.concatenate([DA.ravel(), DB.ravel()])
    medv = float(np.median(vals))
    sig = 1.4826 * float(np.median(np.abs(vals - medv)))
    sig = max(sig, 1e-6)
    sig2 = sig * sig

    PA = np.maximum(DA, 0.0)
    PB = np.maximum(DB, 0.0)

    def _count(P):
        mx = nd.maximum_filter(P, size=3, mode='nearest')
        return int(np.sum((P >= mx) & (P > 1.6 * sig)))
    dens = 0.5 * (_count(PA) + _count(PB)) / float(PA.size)
    dens = float(np.clip(dens, 0.005, 0.16))
    sigma_s = float(np.clip(np.sqrt(6.0 / (np.pi * dens)), 4.0, 11.0))

    u0, v0 = _initial(PA, PB)
    if not (np.isfinite(u0) and np.isfinite(v0)):
        u0 = v0 = 0.0
    pu = np.array([u0, 0.0, 0.0, 0.0, 0.0, 0.0])
    pv = np.array([v0, 0.0, 0.0, 0.0, 0.0, 0.0])

    n = 128
    Y, X = np.mgrid[:n, :n].astype(float)
    xn = (X - 63.5) / 10.0
    yn = (Y - 63.5) / 10.0
    xn2, yn2, xyn = xn * xn, yn * yn, xn * yn

    off_big = (-20, -10, 0, 10, 20)
    off_mid = (-16, -8, 0, 8, 16)
    off_fin = (-8, -4, 0, 4, 8)
    stages = (
        (25, 8, off_big, 32.0, 1),
        (15, 5, off_big, 24.0, 1),
        (11, 3, off_mid, 16.0, 3),
        (11, 2, off_fin, 12.0, 3),
    )

    final_Aw = final_Bw = None
    base_pu = pu.copy()
    base_pv = pv.copy()

    for si, (W, R, offs, sigma_px, order) in enumerate(stages):
        U = pu[0] + pu[1] * xn + pu[2] * yn + pu[3] * xn2 + pu[4] * xyn + pu[5] * yn2
        V = pv[0] + pv[1] * xn + pv[2] * yn + pv[3] * xn2 + pv[4] * xyn + pv[5] * yn2
        U = np.clip(U, -12.0, 12.0)
        V = np.clip(V, -12.0, 12.0)

        yA, xA = Y - 0.5 * V, X - 0.5 * U
        yB, xB = Y + 0.5 * V, X + 0.5 * U
        Aw = nd.map_coordinates(PA, [yA, xA], order=order, mode='constant', cval=0.0)
        Bw = nd.map_coordinates(PB, [yB, xB], order=order, mode='constant', cval=0.0)

        if si == len(stages) - 1:
            final_Aw, final_Bw = Aw, Bw
            base_pu, base_pv = pu.copy(), pv.copy()

        x, y, us, vs, wt = _measure(Aw, Bw, W, R, sig2, sigma_px, offs)
        if len(x) >= 1:
            cu, cv = _fit_res(x, y, us, vs, wt, W)
            pu += cu
            pv += cv

    m2 = 8.25 / 100.0
    base_u = float(base_pu[0] + (base_pu[3] + base_pu[5]) * m2)
    base_v = float(base_pv[0] + (base_pv[3] + base_pv[5]) * m2)
    poly_u = float(pu[0] + (pu[3] + pu[5]) * m2)
    poly_v = float(pv[0] + (pv[3] + pv[5]) * m2)
    pres_u, pres_v = poly_u - base_u, poly_v - base_v

    gu = gv = rho = qavg = 0.0
    if final_Aw is not None:
        gu, gv, rho, qavg, _ = _gabor_residual(final_Aw, final_Bw, sigma_s)

    alpha = 0.80 * float(np.clip((rho - 0.18) / 0.52, 0.0, 1.0))
    alpha *= float(np.clip(qavg / 0.10, 0.0, 1.0))
    if np.hypot(gu - pres_u, gv - pres_v) > 1.6:
        alpha *= 0.25
    if np.hypot(gu, gv) > 3.2 or not np.all(np.isfinite([gu, gv, pres_u, pres_v])):
        alpha = 0.0

    res_u = alpha * gu + (1.0 - alpha) * pres_u
    res_v = alpha * gv + (1.0 - alpha) * pres_v
    final_u = base_u + res_u
    final_v = base_v + res_v

    if not (np.isfinite(final_u) and np.isfinite(final_v)):
        return float(u0), float(v0)
    return float(np.clip(final_u, -12.0, 12.0)), float(np.clip(final_v, -12.0, 12.0))
