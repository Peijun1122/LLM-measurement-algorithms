import numpy as np
from scipy import ndimage as nd


def _subpix(C, j, i):
    n0, n1 = C.shape
    dx = dy = 0.0
    if 0 < i < n1 - 1:
        l, c, r = C[j, i - 1], C[j, i], C[j, i + 1]
        d = l - 2.0 * c + r
        if d < -1e-12:
            dx = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < j < n0 - 1:
        u, c, d = C[j - 1, i], C[j, i], C[j + 1, i]
        q = u - 2.0 * c + d
        if q < -1e-12:
            dy = float(np.clip(0.5 * (u - d) / q, -0.5, 0.5))
    return dx, dy


def _integral_boxes(b, p):
    q = b.shape[0]
    s1 = np.zeros((q + 1, q + 1), float)
    s2 = np.zeros((q + 1, q + 1), float)
    s1[1:, 1:] = np.cumsum(np.cumsum(b, axis=0), axis=1)
    s2[1:, 1:] = np.cumsum(np.cumsum(b * b, axis=0), axis=1)
    r = (q - p) // 2
    i0 = np.arange(2 * r + 1)
    i1 = i0 + p
    def box(S):
        return (S[i1[:, None], i1[None, :]]
                - S[i0[:, None], i1[None, :]]
                - S[i1[:, None], i0[None, :]]
                + S[i0[:, None], i0[None, :]])
    return box(s1), box(s2)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    def prep(I):
        D = I - G
        P = nd.gaussian_filter(D, 0.60) - nd.gaussian_filter(D, 3.20)
        med = float(np.median(P))
        sc = 1.4826 * float(np.median(np.abs(P - med))) + 1e-9
        return (P - med) / sc

    PA = prep(A)
    PB = prep(B)

    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2

    # Centre-localised initial translation.
    win = np.exp(-r2 / (2.0 * 16.0 ** 2))
    wa = PA * win
    wa -= float((wa * win).sum() / (win * win).sum()) * win
    C0 = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(wa)) * np.fft.fft2(PB)).real
    )
    cc = n // 2
    Rg = 10
    S = C0[cc - Rg:cc + Rg + 1, cc - Rg:cc + Rg + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    sx, sy = _subpix(S, jj, ii)
    ug = (ii - Rg) + sx
    vg = (jj - Rg) + sy

    bu = int(round(ug))
    bv = int(round(vg))

    # Overlapping local patch correlations around the centre.
    P = 24
    R = 6
    Q = P + 2 * R
    NFFT = 64
    offs = (-16, -8, 0, 8, 16)

    xs, ys, us, vs, ws = [], [], [], [], []
    half = (P - 1) / 2.0

    for dyc in offs:
        for dxc in offs:
            cy = c + dyc
            cx = c + dxc
            ay0 = int(round(cy - half))
            ax0 = int(round(cx - half))
            by0 = ay0 + bv - R
            bx0 = ax0 + bu - R
            if (ay0 < 0 or ax0 < 0 or ay0 + P > n or ax0 + P > n or
                    by0 < 0 or bx0 < 0 or by0 + Q > n or bx0 + Q > n):
                continue

            a = PA[ay0:ay0 + P, ax0:ax0 + P].copy()
            a -= a.mean()
            va = float((a * a).sum())
            if va < 1e-6:
                continue

            b = PB[by0:by0 + Q, bx0:bx0 + Q]
            sum1, sum2 = _integral_boxes(b, P)
            varb = sum2 - sum1 * sum1 / float(P * P)
            varb = np.maximum(varb, 1e-3)

            FA = np.fft.rfft2(a[::-1, ::-1], s=(NFFT, NFFT))
            FB = np.fft.rfft2(b, s=(NFFT, NFFT))
            conv = np.fft.irfft2(FB * FA, s=(NFFT, NFFT))
            s0 = P - 1
            raw = conv[s0:s0 + 2 * R + 1, s0:s0 + 2 * R + 1]
            Czn = raw / np.sqrt(va * varb)

            pj, pi = np.unravel_index(np.argmax(Czn), Czn.shape)
            cp = float(Czn[pj, pi])
            if not np.isfinite(cp) or cp <= 0.0:
                continue

            mC = float(Czn.mean())
            sC = float(Czn.std()) + 1e-9
            z = (cp - mC) / sC
            if z < 0.8:
                continue

            dx, dy = _subpix(Czn, pj, pi)
            lu = bu + (pi - R) + dx
            lv = bv + (pj - R) + dy

            rr = dxc * dxc + dyc * dyc
            gw = np.exp(-rr / (2.0 * 17.0 ** 2))
            wt = max(cp, 0.0) ** 2 * max(z - 1.0, 0.02) * gw
            if wt <= 0.0 or not np.isfinite(wt):
                continue

            xs.append(dxc)
            ys.append(dyc)
            us.append(lu)
            vs.append(lv)
            ws.append(wt)

    if len(ws) < 8:
        return float(np.clip(ug, -10.0, 10.0)), float(np.clip(vg, -10.0, 10.0))

    dxa = np.asarray(xs, float)
    dya = np.asarray(ys, float)
    ua = np.asarray(us, float)
    va_ = np.asarray(vs, float)
    w0 = np.asarray(ws, float)

    SCL = 16.0
    xn = dxa / SCL
    yn = dya / SCL
    Xd = np.column_stack([
        np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn
    ])

    def wfit(w):
        sw = float(w.sum()) + 1e-12
        H = Xd.T @ (Xd * w[:, None])
        H += np.diag([1e-8, 1e-5, 1e-5, 1e-3, 1e-3, 1e-3]) * sw
        H += 1e-10 * np.eye(6)
        try:
            cu = np.linalg.solve(H, Xd.T @ (w * ua))
            cv = np.linalg.solve(H, Xd.T @ (w * va_))
        except np.linalg.LinAlgError:
            return None, None
        return cu, cv

    ww = w0.copy()
    cu = cv = None
    for _ in range(4):
        cu, cv = wfit(ww)
        if cu is None:
            break
        ru = ua - Xd @ cu
        rv = va_ - Xd @ cv
        res = np.hypot(ru, rv)
        sc = 1.4826 * float(np.median(res)) + 1e-6
        sc = float(np.clip(sc, 0.18, 1.4))
        ww = w0 / (1.0 + (res / (2.0 * sc)) ** 2)

    if cu is None or not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
        return float(np.clip(ug, -10.0, 10.0)), float(np.clip(vg, -10.0, 10.0))

    # Local patch correlation measures the field averaged over a P x P patch.
    # Evaluate the fitted quadratic at the mean of the central 10 x 10 pixels.
    var_patch = (P * P - 1.0) / 12.0
    var_ten = (10.0 * 10.0 - 1.0) / 12.0
    corr = (var_ten - var_patch) / (SCL * SCL)

    u = float(cu[0] + corr * (cu[3] + cu[5]))
    v = float(cv[0] + corr * (cv[3] + cv[5]))

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 10.0 or abs(v) > 10.0:
        return float(np.clip(ug, -10.0, 10.0)), float(np.clip(vg, -10.0, 10.0))

    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))
