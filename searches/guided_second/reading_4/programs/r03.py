import numpy as np
from scipy import ndimage as nd


def _box_all(P, W):
    n = P.shape[0]
    cs = np.zeros((n + 1, n + 1), float)
    cs[1:, 1:] = np.cumsum(np.cumsum(P, 0), 1)
    return (cs[W:, W:] - cs[:-W, W:] - cs[W:, :-W] + cs[:-W, :-W])


def _par(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    HA = A - G
    HB = B - G

    DA = nd.gaussian_filter(HA, 0.7) - nd.gaussian_filter(HA, 2.8)
    DB = nd.gaussian_filter(HB, 0.7) - nd.gaussian_filter(HB, 2.8)

    vals = np.concatenate([DA.ravel(), DB.ravel()])
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sig = 1.4826 * mad
    if sig <= 1e-9:
        sig = max(float(np.std(vals)), 1e-6)

    PA = np.maximum(DA, 0.0)
    PB = np.maximum(DB, 0.0)
    PS = PA + PB

    W = 7
    h = W // 2
    R = 9
    S = 2 * R + 1
    L = W + 2 * R
    N2 = W * W
    reg = 0.45 * N2 * sig * sig

    SA = _box_all(PA, W)
    SSA = _box_all(PA * PA, W)
    SB = _box_all(PB, W)
    SSB = _box_all(PB * PB, W)

    mx = nd.maximum_filter(PS, size=3)
    yy, xx = np.mgrid[:128, :128]
    inside = (yy >= 18) & (yy < 110) & (xx >= 18) & (xx < 110)

    mask = (PS >= mx) & (PS > 1.5 * sig) & inside
    cand = np.argwhere(mask)
    if len(cand) < 12:
        mask = (PS >= mx) & (PS > 0.7 * sig) & inside
        cand = np.argwhere(mask)
    if len(cand) == 0:
        return 0.0, 0.0

    cy = cand[:, 0].astype(float)
    cx = cand[:, 1].astype(float)
    strength = PS[cand[:, 0], cand[:, 1]]
    score = strength * np.exp(
        -((cy - 63.5) ** 2 + (cx - 63.5) ** 2) / (2.0 * 45.0 ** 2)
    )
    order = np.argsort(-score, kind='stable')
    if len(order) > 260:
        order = order[:260]
    cand = cand[order]

    xs = []
    ys = []
    us = []
    vs = []
    ws = []

    e_reg = 0.5 * (L * L) * sig * sig

    for y0i, x0i in cand:
        y0i = int(y0i)
        x0i = int(x0i)

        sy = y0i - h - R
        sx = x0i - h - R
        if sy < 0 or sx < 0 or sy + L > 128 or sx + L > 128:
            continue

        QA = PA[sy:sy + L, sx:sx + L]
        QB = PB[sy:sy + L, sx:sx + L]

        TA = QA[R:R + W, R:R + W]
        TB = QB[R:R + W, R:R + W]
        tA = TA - TA.mean()
        tB = TB - TB.mean()
        saA = float(np.sum(tA * tA))
        saB = float(np.sum(tB * tB))

        numF = nd.correlate(QB, tA, mode='constant', cval=0.0)
        numF = numF[h:h + S, h:h + S]
        numR = nd.correlate(QA, tB, mode='constant', cval=0.0)
        numR = numR[h:h + S, h:h + S]

        sB = SB[sy:sy + S, sx:sx + S]
        ssB = SSB[sy:sy + S, sx:sx + S]
        sA = SA[sy:sy + S, sx:sx + S]
        ssA = SSA[sy:sy + S, sx:sx + S]

        varB = np.maximum(ssB - (sB * sB) / N2, 0.0)
        varA = np.maximum(ssA - (sA * sA) / N2, 0.0)

        denF = np.sqrt((saA + reg) * (varB + reg)) + 1e-12
        denR = np.sqrt((saB + reg) * (varA + reg)) + 1e-12

        CF = numF / denF
        CR = numR / denR
        C = CF + CR[::-1, ::-1]

        j, i = np.unravel_index(np.argmax(C), C.shape)
        if j <= 0 or j >= S - 1 or i <= 0 or i >= S - 1:
            continue

        pk = float(C[j, i])
        floor = float(np.percentile(C, 75))
        q = pk - floor - 0.15
        if q <= 0.0:
            continue

        dx = _par(C[j, i - 1], pk, C[j, i + 1])
        dy = _par(C[j - 1, i], pk, C[j + 1, i])
        u = float(i - R + dx)
        v = float(j - R + dy)

        # symmetric sub-pixel location from the summed particle map
        pdy = _par(PS[y0i - 1, x0i], PS[y0i, x0i], PS[y0i + 1, x0i])
        pdx = _par(PS[y0i, x0i - 1], PS[y0i, x0i], PS[y0i, x0i + 1])

        sAe = float(np.sum(QA * QA))
        sBe = float(np.sum(QB * QB))
        sigfac = (2.0 * np.sqrt((sAe + e_reg) * (sBe + e_reg))
                  / (sAe + sBe + 2.0 * e_reg + 1e-12))

        wt = q * q * sigfac
        if wt <= 0.0:
            continue

        xs.append(x0i + pdx)
        ys.append(y0i + pdy)
        us.append(u)
        vs.append(v)
        ws.append(wt)

    if len(xs) < 4:
        return 0.0, 0.0

    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    us = np.asarray(us, float)
    vs = np.asarray(vs, float)
    base = np.asarray(ws, float)

    # Adaptive locality: about 25 effective samples in the Gaussian kernel.
    rr = np.hypot(xs - 63.5, ys - 63.5)
    rs = np.sort(rr)
    kt = min(len(rs) - 1, 30)
    sig_s = float(np.clip(rs[kt] / 1.6, 13.0, 28.0))

    spatial = np.exp(-(rr * rr) / (2.0 * sig_s * sig_s))
    base = base * spatial
    keep = base > (1e-7 * (np.max(base) + 1e-30))
    if np.count_nonzero(keep) >= 4:
        xs, ys, us, vs, base = xs[keep], ys[keep], us[keep], vs[keep], base[keep]

    X = (xs - 63.5) / 20.0
    Y = (ys - 63.5) / 20.0

    if len(xs) >= 10:
        D = np.column_stack([
            np.ones_like(X), X, Y, X * X, X * Y, Y * Y
        ])
        quadratic = True
    else:
        D = np.column_stack([np.ones_like(X), X, Y])
        quadratic = False

    w = np.maximum(base, 1e-12)
    coef = np.zeros((D.shape[1], 2), float)

    for it in range(4):
        H = D.T @ (D * w[:, None])
        H += np.eye(D.shape[1]) * (1e-7 * np.trace(H) + 1e-12)
        rhs = D.T @ (w[:, None] * np.column_stack([us, vs]))
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return 0.0, 0.0

        if it < 3:
            ru = us - D @ coef[:, 0]
            rv = vs - D @ coef[:, 1]
            res = np.hypot(ru, rv)
            delta = max(1.2, 2.5 * float(np.median(res)))
            hub = np.minimum(1.0, delta / (res + 1e-9))
            w = np.maximum(base, 1e-12) * hub

    u = float(coef[0, 0])
    v = float(coef[0, 1])

    if quadratic:
        # Mean X^2 and Y^2 over the central 10x10 pixels,
        # with coordinates scaled by 20: 8.25 / 400.
        m2 = 8.25 / 400.0
        u += float(coef[3, 0] + coef[5, 0]) * m2
        v += float(coef[3, 1] + coef[5, 1]) * m2

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return u, v
