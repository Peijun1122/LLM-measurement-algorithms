import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    H = np.asarray(I, float) - np.asarray(G, float)
    D = nd.gaussian_filter(H, 0.7, mode='nearest') - nd.gaussian_filter(H, 3.0, mode='nearest')
    return D


def _initial(a, b):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = 0.5 * (n - 1)
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 30.0 ** 2))
    aa = (a - np.median(a)) * w
    bb = (b - np.median(b)) * w
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    R = 10
    q = n // 2
    S = C[q - R:q + R + 1, q - R:q + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    du = _p3(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < 2 * R else 0.0
    dv = _p3(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < 2 * R else 0.0
    return float(np.clip(i - R + du, -9.0, 9.0)), float(np.clip(j - R + dv, -9.0, 9.0))


def _search(Q, t, W, R):
    sw = sliding_window_view(Q, (W, W))
    return np.tensordot(sw, t, axes=([2, 3], [0, 1]))


def _fit_res(x, y, us, vs, base, W):
    n = len(x)
    outu = np.zeros(6)
    outv = np.zeros(6)
    if n == 0:
        return outu, outv
    good = base > 1e-12
    if np.count_nonzero(good) < 1:
        return outu, outv
    x, y, us, vs, base = x[good], y[good], us[good], vs[good], base[good]
    n = len(x)
    delta = (W * W - 1.0) / 1200.0
    D = np.column_stack([np.ones(n), x, y, x * x + delta, x * y, y * y + delta])
    if n >= 8:
        idx = [0, 1, 2, 3, 4, 5]
    elif n >= 5:
        idx = [0, 1, 2]
    elif n >= 2:
        idx = [0, 1, 2]
    else:
        idx = [0]
    Ds = D[:, idx]
    k = Ds.shape[1]
    w = base.copy()
    coef_u = np.zeros(k)
    coef_v = np.zeros(k)
    for it in range(3):
        H = Ds.T @ (Ds * w[:, None])
        tr = max(float(np.trace(H)), 1e-12)
        H += np.eye(k) * (1e-6 * tr / k + 1e-12)
        rhs = Ds.T @ (w[:, None] * np.column_stack([us, vs]))
        try:
            cf = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            cf = np.linalg.lstsq(H, rhs, rcond=None)[0]
        coef_u, coef_v = cf[:, 0], cf[:, 1]
        if it < 2:
            ru = us - Ds @ coef_u
            rv = vs - Ds @ coef_v
            res = np.hypot(ru, rv)
            med = float(np.median(res))
            delta_r = max(0.55, 2.5 * med)
            hub = np.minimum(1.0, delta_r / (res + 1e-9))
            w = base * hub
    for j, ci in enumerate(idx):
        outu[ci] = coef_u[j]
        outv[ci] = coef_v[j]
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
    c0 = 64.0
    for oy in offsets:
        for ox in offsets:
            cy = int(round(c0 + oy))
            cx = int(round(c0 + ox))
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
            numF = _search(QB, tA, W, R)
            numR = _search(QA, tB, W, R)

            vBs = vb[cy - R:cy + R + 1, cx - R:cx + R + 1]
            vAs = va[cy - R:cy + R + 1, cx - R:cx + R + 1]
            denF = np.sqrt((saA + reg) * (vBs + reg)) + 1e-12
            denR = np.sqrt((saB + reg) * (vAs + reg)) + 1e-12
            CF = numF / denF
            CR = numR / denR
            C = CF + CR[::-1, ::-1]

            j, i = np.unravel_index(np.argmax(C), C.shape)
            pk = float(C[j, i])
            qv = pk - float(np.median(C))
            if qv < 0.16:
                continue
            edge = (j == 0 or j == S - 1 or i == 0 or i == S - 1)
            if edge:
                dx = dy = 0.0
            else:
                dx = _p3(C[j, i - 1], pk, C[j, i + 1])
                dy = _p3(C[j - 1, i], pk, C[j + 1, i])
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
            if wt <= 0.0:
                continue
            xs.append((cx - 63.5) / 10.0)
            ys.append((cy - 63.5) / 10.0)
            us.append(u)
            vs.append(v)
            ws.append(wt)

    if not xs:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0)
    return (np.asarray(xs), np.asarray(ys), np.asarray(us),
            np.asarray(vs), np.asarray(ws))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    DA = _prep(A, G)
    DB = _prep(B, G)
    vals = np.concatenate([DA.ravel(), DB.ravel()])
    sig = 1.4826 * float(np.median(np.abs(vals - np.median(vals))))
    sig2 = max(sig * sig, 1e-8)

    PA = np.maximum(DA, 0.0)
    PB = np.maximum(DB, 0.0)

    u0, v0 = _initial(PA, PB)
    pu = np.array([u0, 0.0, 0.0, 0.0, 0.0, 0.0])
    pv = np.array([v0, 0.0, 0.0, 0.0, 0.0, 0.0])

    n = 128
    Y, X = np.mgrid[:n, :n].astype(float)
    xn = (X - 63.5) / 10.0
    yn = (Y - 63.5) / 10.0
    xn2 = xn * xn
    yn2 = yn * yn
    xyn = xn * yn

    off_big = (-20, -10, 0, 10, 20)
    off_mid = (-16, -8, 0, 8, 16)
    off_fin = (-8, -4, 0, 4, 8)

    stages = (
        (25, 8, off_big, 32.0, 1),
        (15, 5, off_big, 24.0, 1),
        (11, 3, off_mid, 16.0, 3),
        (11, 2, off_fin, 12.0, 3),
    )

    for W, R, offs, sigma_px, order in stages:
        U = pu[0] + pu[1] * xn + pu[2] * yn + pu[3] * xn2 + pu[4] * xyn + pu[5] * yn2
        V = pv[0] + pv[1] * xn + pv[2] * yn + pv[3] * xn2 + pv[4] * xyn + pv[5] * yn2

        yA = Y - 0.5 * V
        xA = X - 0.5 * U
        yB = Y + 0.5 * V
        xB = X + 0.5 * U

        Aw = nd.map_coordinates(PA, [yA, xA], order=order, mode='constant', cval=0.0)
        Bw = nd.map_coordinates(PB, [yB, xB], order=order, mode='constant', cval=0.0)

        x, y, us, vs, wt = _measure(Aw, Bw, W, R, sig2, sigma_px, offs)
        if len(x) >= 2:
            cu, cv = _fit_res(x, y, us, vs, wt, W)
            pu += cu
            pv += cv

    m2 = 8.25 / 100.0
    u = float(pu[0] + (pu[3] + pu[5]) * m2)
    v = float(pv[0] + (pv[3] + pv[5]) * m2)

    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
