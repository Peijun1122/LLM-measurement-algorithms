import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D = D - nd.gaussian_filter(D, 2.2)
    D = nd.gaussian_filter(D, 0.45)
    med = np.median(D)
    s = 1.4826 * np.median(np.abs(D - med)) + 1e-6
    Z = (D - med) / s
    # Bright particles are positive; clipping negatives rejects residual
    # camera background, halos and most positive sky noise.
    P = np.maximum(Z - 0.40, 0.0)
    return np.minimum(P, 10.0)


def _peak_on_S(S, denom):
    # S is centered at zero displacement; index 1..-2 is the search region.
    T = S[1:-1, 1:-1]
    jj, ii = np.unravel_index(np.argmax(T), T.shape)
    j, i = jj + 1, ii + 1
    c0 = float(S[j, i])
    if c0 <= 0.0 or denom <= 1e-12:
        return None
    cy = j - (S.shape[0] // 2)
    cx = i - (S.shape[1] // 2)
    dy = 0.0
    dx = 0.0
    denx = S[j, i - 1] - 2.0 * c0 + S[j, i + 1]
    deny = S[j - 1, i] - 2.0 * c0 + S[j + 1, i]
    if denx < -1e-12:
        dx = float(np.clip(0.5 * (S[j, i - 1] - S[j, i + 1]) / denx, -0.5, 0.5))
    if deny < -1e-12:
        dy = float(np.clip(0.5 * (S[j - 1, i] - S[j + 1, i]) / deny, -0.5, 0.5))
    return float(cx + dx), float(cy + dy), c0 / denom


def _patch_shifts(PA, PB):
    w = 32
    N = 64
    R = 12
    win = np.outer(np.hanning(w), np.hanning(w))
    offs = (-16, -8, 0, 8, 16)
    xs, ys, us, vs, ws = [], [], [], [], []

    for dy in offs:
        for dx in offs:
            y0 = 48 + dy
            x0 = 48 + dx
            a = PA[y0:y0 + w, x0:x0 + w]
            b = PB[y0:y0 + w, x0:x0 + w]
            a = (a - a.mean()) * win
            b = (b - b.mean()) * win
            ea = float(np.sum(a * a))
            eb = float(np.sum(b * b))
            if ea < 1e-4 or eb < 1e-4:
                continue
            fa = np.fft.fft2(a, s=(N, N))
            fb = np.fft.fft2(b, s=(N, N))
            C = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)
            cn = N // 2
            S = C[cn - R - 1:cn + R + 2, cn - R - 1:cn + R + 2]
            denom = np.sqrt(ea * eb)
            pf = _peak_on_S(S, denom)
            pr = _peak_on_S(S[::-1, ::-1], denom)
            if pf is None or pr is None:
                continue
            uf, vf, rf = pf
            ur, vr, rr = pr
            if abs(uf) > 9.5 or abs(vf) > 9.5 or abs(ur) > 9.5 or abs(vr) > 9.5:
                continue
            if rf < 0.02 or rr < 0.02:
                continue
            disc = np.hypot(uf + ur, vf + vr)
            if disc > 2.5:
                continue
            u = 0.5 * (uf - ur)
            v = 0.5 * (vf - vr)
            if np.hypot(u, v) > 10.5:
                continue
            rm = np.clip(min(rf, rr), 0.0, 1.25)
            wgt = (rm * rm) * np.exp(-0.5 * (disc / 1.1) ** 2)
            wgt *= np.exp(-(dx * dx + dy * dy) / (2.0 * 18.0 * 18.0))
            if wgt > 1e-5:
                xs.append(float(dx))
                ys.append(float(dy))
                us.append(u)
                vs.append(v)
                ws.append(float(wgt))

    if not xs:
        return None
    return (np.asarray(xs), np.asarray(ys), np.asarray(us),
            np.asarray(vs), np.asarray(ws))


def _robust_fit(x, y, u, v, wb):
    L = 16.0
    xn = x / L
    yn = y / L
    sw = float(np.sum(wb))
    if sw <= 1e-8:
        return None
    neff = (sw * sw) / (float(np.sum(wb * wb)) + 1e-12)
    if neff < 4.5:
        return None

    J1 = np.column_stack((np.ones_like(xn), xn, yn))
    W = wb.copy()
    cu1 = np.zeros(3)
    cv1 = np.zeros(3)
    for _ in range(5):
        M = J1.T @ (J1 * W[:, None]) + np.diag(
            np.array([1e-6, 0.02, 0.02]) * (sw + 1e-6))
        cu1 = np.linalg.solve(M, J1.T @ (W * u))
        cv1 = np.linalg.solve(M, J1.T @ (W * v))
        eu = u - J1 @ cu1
        ev = v - J1 @ cv1
        res = np.sqrt(eu * eu + ev * ev)
        sc = max(0.22, 1.4826 * float(np.median(res)))
        W = wb / (1.0 + (res / (2.3 * sc)) ** 2)

    eu = u - J1 @ cu1
    ev = v - J1 @ cv1
    res1 = np.sqrt(eu * eu + ev * ev)
    sc1 = max(0.22, 1.4826 * float(np.median(res1)))
    Wq0 = wb / (1.0 + (res1 / (2.3 * sc1)) ** 2)

    J2 = np.column_stack((np.ones_like(xn), xn, yn,
                          xn * xn, xn * yn, yn * yn))
    W = Wq0.copy()
    cu2 = np.zeros(6)
    cv2 = np.zeros(6)
    regv = np.array([1e-6, 0.02, 0.02, 0.50, 0.50, 0.50]) * (sw + 1e-6)
    for _ in range(4):
        M = J2.T @ (J2 * W[:, None]) + np.diag(regv)
        cu2 = np.linalg.solve(M, J2.T @ (W * u))
        cv2 = np.linalg.solve(M, J2.T @ (W * v))
        eu = u - J2 @ cu2
        ev = v - J2 @ cv2
        res = np.sqrt(eu * eu + ev * ev)
        sc = max(0.22, 1.4826 * float(np.median(res)))
        W = wb / (1.0 + (res / (2.3 * sc)) ** 2)

    # Patch correlations average over a 32-pixel patch. Deconvolve the fitted
    # quadratic slightly when evaluating the central 10x10 mean.
    corrfac = (32.0 * 32.0 / 12.0 - 8.25) / (L * L)
    du = float(np.clip(cu2[3] + cu2[5], -3.0, 3.0))
    dv = float(np.clip(cv2[3] + cv2[5], -3.0, 3.0))
    u0 = cu2[0] - corrfac * du
    v0 = cv2[0] - corrfac * dv
    p = np.array([
        float(np.clip(u0, -11.0, 11.0)),
        float(np.clip(cu1[1], -4.0, 4.0)),
        float(np.clip(cu1[2], -4.0, 4.0)),
        float(np.clip(v0, -11.0, 11.0)),
        float(np.clip(cv1[1], -4.0, 4.0)),
        float(np.clip(cv1[2], -4.0, 4.0))
    ])
    if not np.all(np.isfinite(p)):
        return None
    return p


def _global_init(A, B):
    n = A.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    wg = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 18.0 * 18.0))
    a = (A - A.mean()) * wg
    b = (B - B.mean()) * wg
    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)
    R = 12
    cn = n // 2
    S = C[cn - R - 1:cn + R + 2, cn - R - 1:cn + R + 2]
    denom = np.sqrt(float(np.sum(a * a) * np.sum(b * b)) + 1e-12)
    pf = _peak_on_S(S, denom)
    pr = _peak_on_S(S[::-1, ::-1], denom)
    if pf is None or pr is None:
        return 0.0, 0.0
    u = 0.5 * (pf[0] - pr[0])
    v = 0.5 * (pf[1] - pr[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))


def _lk(A, B, p0):
    n = A.shape[0]
    c = (n - 1) / 2.0
    m = 80
    k = (n - m) // 2
    Y, X = np.mgrid[k:k + m, k:k + m].astype(float)
    xn = (X - c) / 16.0
    yn = (Y - c) / 16.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    p = np.asarray(p0, float).copy()

    for blur, iters, sig in ((0.85, 5, 16.0), (0.0, 6, 13.0)):
        if blur > 0.0:
            aa = nd.gaussian_filter(A, blur)
            bb = nd.gaussian_filter(B, blur)
        else:
            aa = A
            bb = B
        ay, ax = np.gradient(aa)
        by, bx = np.gradient(bb)
        ac = aa[k:k + m, k:k + m]
        wbase = np.exp(-r2 / (2.0 * sig * sig))

        for _ in range(iters):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            xx = X + U
            yy = Y + V
            valid = ((xx > 1.5) & (xx < n - 2.5) &
                     (yy > 1.5) & (yy < n - 2.5)).astype(float)
            bw = nd.map_coordinates(bb, [yy, xx], order=3, mode="nearest")
            bxs = nd.map_coordinates(bx, [yy, xx], order=1, mode="nearest")
            bys = nd.map_coordinates(by, [yy, xx], order=1, mode="nearest")
            axs = nd.map_coordinates(ax, [yy, xx], order=1, mode="nearest")
            ays = nd.map_coordinates(ay, [yy, xx], order=1, mode="nearest")
            # Use the reference-frame A gradient, supplemented at particles
            # present only in B through the symmetric average.
            gx = 0.5 * (axs + bxs)
            gy = 0.5 * (ays + bys)
            r = bw - ac

            den = float(np.sum(wbase * valid)) + 1e-12
            sc = np.sqrt(float(np.sum(wbase * valid * r * r)) / den)
            cc = 2.5 * max(sc, 0.22)
            w = wbase * valid / (1.0 + (r / cc) ** 2)

            J = np.stack([
                gx, gx * xn, gx * yn,
                gy, gy * xn, gy * yn
            ], axis=-1).reshape(-1, 6)
            wv = w.reshape(-1)
            rv = r.reshape(-1)
            H = J.T @ (J * wv[:, None])
            rhs = -(J.T @ (wv * rv))
            tr = np.trace(H) / 6.0 + 1e-12
            rel = 1e-4 * tr + 1e-4
            H = H + np.diag([rel, 4.0 * rel, 4.0 * rel,
                             rel, 4.0 * rel, 4.0 * rel])
            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -0.8, 0.8)
            dp[3] = np.clip(dp[3], -0.8, 0.8)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.6, 0.6)
            p += dp
            p[1] = np.clip(p[1], -5.0, 5.0)
            p[2] = np.clip(p[2], -5.0, 5.0)
            p[4] = np.clip(p[4], -5.0, 5.0)
            p[5] = np.clip(p[5], -5.0, 5.0)
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break
    return p


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    PA = _prep(A, G)
    PB = _prep(B, G)

    patch = _patch_shifts(PA, PB)
    p_init = None
    if patch is not None:
        p_init = _robust_fit(*patch)

    if p_init is None:
        u0, v0 = _global_init(PA, PB)
        p_init = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    pf = _lk(PA, PB, p_init)
    prev = np.array([-p_init[0], -p_init[1], -p_init[2],
                     -p_init[3], -p_init[4], -p_init[5]], float)
    pr = _lk(PB, PA, prev)

    u = 0.5 * (float(pf[0]) - float(pr[0]))
    v = 0.5 * (float(pf[3]) - float(pr[3]))

    if not (np.isfinite(u) and np.isfinite(v)):
        u = 0.5 * (float(p_init[0]) - float(p_init[0]))
        v = 0.0
        if patch is not None:
            # Last-resort patch-fit center value.
            pp = _robust_fit(*patch)
            if pp is not None:
                u, v = float(pp[0]), float(pp[3])
    return float(u), float(v)
