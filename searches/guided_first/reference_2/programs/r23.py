import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-14:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _corr_init(C, D, crop=64, sig=10.0, R=9):
    st = (128 - crop) // 2
    Cc = C[st:st + crop, st:st + crop]
    Dc = D[st:st + crop, st:st + crop]
    yy, xx = np.mgrid[:crop, :crop].astype(float)
    c = (crop - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sig * sig))
    a = (Cc - Cc.mean()) * w
    b = Dc - Dc.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    mid = crop // 2
    S = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    iy = int(min(max(iy, 1), 2 * R - 1))
    ix = int(min(max(ix, 1), 2 * R - 1))
    u = (ix - R) + _p3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1])
    v = (iy - R) + _p3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix])
    return float(u), float(v)


def _basis(X, Y, quad):
    x = (X - 63.5) / 10.0
    y = (Y - 63.5) / 10.0
    one = np.ones_like(x)
    if quad:
        return np.stack([one, x, y, x * x, x * y, y * y], axis=-1)
    return np.stack([one, x, y], axis=-1)


def _to_quad(p):
    return np.array([p[0], p[1], p[2], 0.0, 0.0, 0.0,
                     p[3], p[4], p[5], 0.0, 0.0, 0.0], dtype=float)


def _fit_model(pyr, p0, sigw, quad, mask, n=56, levels=None):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    F3 = _basis(Xg, Yg, quad)
    m = F3.shape[-1]
    F = F3.reshape(-1, m)
    N = F.shape[0]
    p = np.asarray(p0, dtype=float).copy()

    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
    w0 = (np.exp(-rr / (2.0 * sigw * sigw)) *
          mask[st:st + n, st:st + n]).ravel()
    if levels is None:
        levels = pyr

    for af, bf, sg, iters, order in levels:
        a = af[st:st + n, st:st + n]
        ay, ax = np.gradient(a)
        axf = ax.ravel()
        ayf = ay.ravel()

        for _ in range(iters):
            U = (F @ p[:m]).reshape(n, n)
            V = (F @ p[m:2 * m]).reshape(n, n)
            yy = Yg + V
            xx = Xg + U
            bw = nd.map_coordinates(bf, [yy, xx], order=order, mode='nearest')
            gy, gx = np.gradient(bw)
            r = bw - a

            inside = ((yy >= 0.0) & (yy <= 127.0) &
                      (xx >= 0.0) & (xx <= 127.0)).ravel()
            base = w0 * inside.astype(float)
            den = float(base.sum())
            if den < 20.0:
                break
            rf = r.ravel()
            off = float((base * rf).sum()) / den
            rf = rf - off
            rms = np.sqrt(float((base * rf * rf).sum()) / den) + 1e-9
            w = base / (1.0 + (rf / (2.4 * rms)) ** 2)

            gxf = 0.5 * (axf + gx.ravel())
            gyf = 0.5 * (ayf + gy.ravel())
            J = np.empty((N, 2 * m), dtype=float)
            J[:, :m] = gxf[:, None] * F
            J[:, m:] = gyf[:, None] * F
            H = J.T @ (J * w[:, None])
            rhs = -(J.T @ (w * rf))
            tr = float(np.trace(H)) / (2.0 * m) + 1e-12
            H[np.diag_indices(2 * m)] += 3e-5 * tr + 1e-12

            if quad:
                ridge = 0.032 * tr
                for k in (3, 4, 5, m + 3, m + 4, m + 5):
                    H[k, k] += ridge
                    rhs[k] -= ridge * p[k]
            else:
                ridge = 1e-4 * tr
                for k in (1, 2, m + 1, m + 2):
                    H[k, k] += ridge
                    rhs[k] -= ridge * p[k]

            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -1.15, 1.15)
            dp[m] = np.clip(dp[m], -1.15, 1.15)
            dp[1:3] = np.clip(dp[1:3], -0.45, 0.45)
            dp[m + 1:m + 3] = np.clip(dp[m + 1:m + 3], -0.45, 0.45)
            if quad:
                for k in (3, 4, 5, m + 3, m + 4, m + 5):
                    dp[k] = np.clip(dp[k], -0.20, 0.20)

            p += dp
            if abs(dp[0]) + abs(dp[m]) < 5e-4:
                break
    return p


def _sym_refine(pyr, p0, sigw, quad, mask, n=56):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    F3 = _basis(Xg, Yg, quad)
    m = F3.shape[-1]
    F = F3.reshape(-1, m)
    N = F.shape[0]
    p = np.asarray(p0, dtype=float).copy()
    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
    w0 = (np.exp(-rr / (2.0 * sigw * sigw)) *
          mask[st:st + n, st:st + n]).ravel()

    for af, bf, sg, iters, order in pyr[1:]:
        n_it = 3 if sg < 0.5 else 2
        for _ in range(n_it):
            U = (F @ p[:m]).reshape(n, n)
            V = (F @ p[m:2 * m]).reshape(n, n)
            ys1, xs1 = Yg - 0.5 * V, Xg - 0.5 * U
            ys2, xs2 = Yg + 0.5 * V, Xg + 0.5 * U
            aw = nd.map_coordinates(af, [ys1, xs1], order=order, mode='nearest')
            bw = nd.map_coordinates(bf, [ys2, xs2], order=order, mode='nearest')
            ay, ax = np.gradient(aw)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - aw

            inside = ((ys1 >= 0.0) & (ys1 <= 127.0) &
                      (xs1 >= 0.0) & (xs1 <= 127.0) &
                      (ys2 >= 0.0) & (ys2 <= 127.0) &
                      (xs2 >= 0.0) & (xs2 <= 127.0)).ravel()
            base = w0 * inside.astype(float)
            den = float(base.sum())
            if den < 20.0:
                break
            rf = r.ravel()
            off = float((base * rf).sum()) / den
            rf = rf - off
            rms = np.sqrt(float((base * rf * rf).sum()) / den) + 1e-9
            w = base / (1.0 + (rf / (2.4 * rms)) ** 2)

            gxf, gyf = gx.ravel(), gy.ravel()
            J = np.empty((N, 2 * m), dtype=float)
            J[:, :m] = gxf[:, None] * F
            J[:, m:] = gyf[:, None] * F
            H = J.T @ (J * w[:, None])
            rhs = -(J.T @ (w * rf))
            tr = float(np.trace(H)) / (2.0 * m) + 1e-12
            H[np.diag_indices(2 * m)] += 3e-5 * tr + 1e-12

            if quad:
                ridge = 0.032 * tr
                for k in (3, 4, 5, m + 3, m + 4, m + 5):
                    H[k, k] += ridge
                    rhs[k] -= ridge * p[k]
            else:
                ridge = 1e-4 * tr
                for k in (1, 2, m + 1, m + 2):
                    H[k, k] += ridge
                    rhs[k] -= ridge * p[k]

            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -0.8, 0.8)
            dp[m] = np.clip(dp[m], -0.8, 0.8)
            dp[1:3] = np.clip(dp[1:3], -0.35, 0.35)
            dp[m + 1:m + 3] = np.clip(dp[m + 1:m + 3], -0.35, 0.35)
            if quad:
                for k in (3, 4, 5, m + 3, m + 4, m + 5):
                    dp[k] = np.clip(dp[k], -0.16, 0.16)

            p += dp
            if abs(dp[0]) + abs(dp[m]) < 5e-4:
                break
    return p


def _local_field(p, quad, q, n=28):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    Fg = _basis(Xg, Yg, quad)
    m = Fg.shape[-1]
    xl = (Xg - 63.5) / 5.0
    yl = (Yg - 63.5) / 5.0
    U = Fg @ p[:m] + q[0] + q[1] * xl + q[2] * yl
    V = Fg @ p[m:2 * m] + q[3] + q[4] * xl + q[5] * yl
    return Yg, Xg, U, V


def _local_score(Cb, Db, p, quad, q, sig=4.6, n=28, par=None):
    Yg, Xg, U, V = _local_field(p, quad, q, n=n)
    ys1, xs1 = Yg - 0.5 * V, Xg - 0.5 * U
    ys2, xs2 = Yg + 0.5 * V, Xg + 0.5 * U
    aw = nd.map_coordinates(Cb, [ys1, xs1], order=3, mode='nearest')
    bw = nd.map_coordinates(Db, [ys2, xs2], order=3, mode='nearest')
    inside = ((ys1 >= 0.0) & (ys1 <= 127.0) &
              (xs1 >= 0.0) & (xs1 <= 127.0) &
              (ys2 >= 0.0) & (ys2 <= 127.0) &
              (xs2 >= 0.0) & (xs2 <= 127.0))
    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
    w = np.exp(-rr / (2.0 * sig * sig)) * inside
    if par is not None:
        pm = (((Xg.astype(int) + Yg.astype(int)) & 1) == par)
        w = w * pm
    sw = float(w.sum()) + 1e-12
    ma = float((w * aw).sum()) / sw
    mb = float((w * bw).sum()) / sw
    da = aw - ma
    db = bw - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-12 or vb < 1e-12:
        return -1e9, 0.0
    cc = float((w * da * db).sum()) / np.sqrt(va * vb)
    if not np.isfinite(cc):
        return -1e9, 0.0
    return cc, va


def _local_refine(af, bf, Cb, Db, p, quad, fitmask, sig_af, noise2):
    n = 28
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)

    c0, c1 = st + 6, st + n - 6
    if np.isfinite(sig_af) and sig_af > 0:
        if float(np.max(np.abs(af[c0:c1, c0:c1]))) < 4.8 * sig_af:
            return 0.0, 0.0

    Fg = _basis(Xg, Yg, quad)
    mg = Fg.shape[-1]
    baseU = Fg @ p[:mg]
    baseV = Fg @ p[mg:2 * mg]
    xl = (Xg - 63.5) / 5.0
    yl = (Yg - 63.5) / 5.0
    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
    mc = fitmask[st:st + n, st:st + n]
    w0 = np.exp(-rr / (2.0 * 4.2 * 4.2)) * mc
    parmask = ((Xg.astype(int) + Yg.astype(int)) & 1)

    s2 = float(sig_af * sig_af) + 1e-12
    lam0 = 3.0 * s2 / (0.80 * 0.80)
    lams = 3.0 * s2 / (0.50 * 0.50)
    xf = xl.ravel()
    yf = yl.ravel()

    def fit_q(par=None):
        q = np.zeros(6, dtype=float)
        sel = None if par is None else (parmask == par)
        min_den = 20.0 if par is None else 12.0
        for _ in range(2):
            U = baseU + q[0] + q[1] * xl + q[2] * yl
            V = baseV + q[3] + q[4] * xl + q[5] * yl
            ys1, xs1 = Yg - 0.5 * V, Xg - 0.5 * U
            ys2, xs2 = Yg + 0.5 * V, Xg + 0.5 * U
            aw = nd.map_coordinates(af, [ys1, xs1], order=3, mode='nearest')
            bw = nd.map_coordinates(bf, [ys2, xs2], order=3, mode='nearest')
            ay, ax = np.gradient(aw)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - aw

            inside = ((ys1 >= 0.0) & (ys1 <= 127.0) &
                      (xs1 >= 0.0) & (xs1 <= 127.0) &
                      (ys2 >= 0.0) & (ys2 <= 127.0) &
                      (xs2 >= 0.0) & (xs2 <= 127.0))
            if sel is None:
                base = (w0 * inside).ravel()
            else:
                base = (w0 * inside * sel).ravel()
            den = float(base.sum())
            if den < min_den:
                break

            rf = r.ravel()
            off = float((base * rf).sum()) / den
            rf = rf - off
            rms = np.sqrt(float((base * rf * rf).sum()) / den) + 1e-9
            w = base / (1.0 + (rf / (4.0 * rms)) ** 2)

            gxf = gx.ravel()
            gyf = gy.ravel()
            J = np.empty((gxf.size, 6), dtype=float)
            J[:, 0] = gxf
            J[:, 1] = gxf * xf
            J[:, 2] = gxf * yf
            J[:, 3] = gyf
            J[:, 4] = gyf * xf
            J[:, 5] = gyf * yf

            H = J.T @ (J * w[:, None])
            rhs = -(J.T @ (w * rf))
            for k in range(6):
                lam = lam0 if (k == 0 or k == 3) else lams
                H[k, k] += lam
                rhs[k] -= lam * q[k]

            try:
                dq = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dq, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
            if not np.all(np.isfinite(dq)):
                break

            dq[0] = np.clip(dq[0], -0.55, 0.55)
            dq[3] = np.clip(dq[3], -0.55, 0.55)
            for k in (1, 2, 4, 5):
                dq[k] = np.clip(dq[k], -0.45, 0.45)
            q += dq
            if np.max(np.abs(dq)) < 5e-4:
                break
        return q

    q = fit_q(None)
    if not np.all(np.isfinite(q)):
        return 0.0, 0.0

    du, dv = float(q[0]), float(q[3])
    if not (np.isfinite(du) and np.isfinite(dv)):
        return 0.0, 0.0
    rad = np.hypot(du, dv)
    if rad > 0.60:
        sc = 0.60 / rad
        q *= sc
    if np.hypot(q[0], q[3]) < 5e-4:
        return 0.0, 0.0

    # Keep r20's same-pixel particle-band validation as the main evidence.
    s_before, va_before = _local_score(Cb, Db, p, quad, np.zeros(6))
    s_after, va_after = _local_score(Cb, Db, p, quad, q)
    if (not np.isfinite(s_before)) or (not np.isfinite(s_after)):
        return 0.0, 0.0
    if s_before < -1e8 or s_after < -1e8:
        return 0.0, 0.0
    if max(va_before, va_after) < 1.6 * noise2:
        return 0.0, 0.0

    delta = s_after - s_before
    if delta <= -0.00005:
        return 0.0, 0.0
    scale = float(np.clip((delta + 0.00005) / 0.00060, 0.0, 1.0))
    if (not np.isfinite(scale)) or scale < 0.04:
        return 0.0, 0.0

    # Cross-validation is only a guard here, not a continuous shrink.
    qe = fit_q(0)
    qo = fit_q(1)
    cv_guard = 1.0
    if np.all(np.isfinite(qe)) and np.all(np.isfinite(qo)):
        s0e, vae = _local_score(Cb, Db, p, quad, np.zeros(6), par=0)
        s0o, vao = _local_score(Cb, Db, p, quad, np.zeros(6), par=1)
        sae, vaae = _local_score(Cb, Db, p, quad, qo, par=0)
        sao, vaao = _local_score(Cb, Db, p, quad, qe, par=1)
        if min(s0e, s0o, sae, sao) > -1e8:
            delta_cv = 0.5 * ((sae - s0e) + (sao - s0o))
            qm = 0.5 * (qe + qo)
            d_half = float(np.hypot(qe[0] - qo[0], qe[3] - qo[3]))
            d_full = float(np.hypot(q[0] - qm[0], q[3] - qm[3]))
            agree = 1.0 / (1.0 + (d_half / 0.55) ** 2 +
                           (d_full / 0.50) ** 2)
            qmag = float(np.hypot(q[0], q[3]))

            if max(vae, vao, vaae, vaao) < 1.6 * noise2:
                cv_guard = 0.0
            elif delta_cv < -0.00010:
                cv_guard = 0.0
            elif delta_cv < 0.00003:
                # Weak held-out evidence: suppress clearly noisy corrections,
                # but retain most of a substantial real local correction.
                weak = float(np.clip((delta_cv + 0.00010) / 0.00013,
                                     0.0, 1.0))
                weak *= (0.55 + 0.45 * agree)
                if qmag > 0.16 and delta_cv > -0.00004 and agree > 0.35:
                    weak = max(weak, 0.68)
                cv_guard = weak
            else:
                cv_guard = 0.92 + 0.08 * agree

            if qmag < 0.09 and (delta_cv < 0.0 or agree < 0.55):
                cv_guard = min(cv_guard, 0.25)

    scale *= cv_guard
    if (not np.isfinite(scale)) or scale < 0.015:
        return 0.0, 0.0

    q *= scale
    du, dv = float(q[0]), float(q[3])
    rad = np.hypot(du, dv)
    if rad > 0.60:
        sc = 0.60 / rad
        du *= sc
        dv *= sc
    return du, dv


def _wscore(Cb, Db, p, quad, sig, n):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    F3 = _basis(Xg, Yg, quad)
    m = F3.shape[-1]
    U = F3 @ p[:m]
    V = F3 @ p[m:2 * m]
    yy, xx = Yg + V, Xg + U
    bw = nd.map_coordinates(Db, [yy, xx], order=3, mode='nearest')
    a = Cb[st:st + n, st:st + n]
    inside = ((yy >= 0.0) & (yy <= 127.0) &
              (xx >= 0.0) & (xx <= 127.0))
    w = np.exp(-((Xg - 63.5) ** 2 + (Yg - 63.5) ** 2) /
               (2.0 * sig * sig)) * inside
    sw = float(w.sum()) + 1e-12
    ma = float((w * a).sum()) / sw
    mb = float((w * bw).sum()) / sw
    da = a - ma
    db = bw - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-12 or vb < 1e-12:
        return -1e9, 0.0
    cc = float((w * da * db).sum()) / np.sqrt(va * vb)
    if not np.isfinite(cc):
        return -1e9, 0.0
    return cc, va


def _score(Cb, Db, p, quad, noise2):
    c_in, va_in = _wscore(Cb, Db, p, quad, 5.5, 48)
    c_wide, va_wide = _wscore(Cb, Db, p, quad, 11.5, 64)
    if (not np.isfinite(c_wide)) or c_wide < -1e8:
        return -1e9
    sig_in = max(va_in - noise2, 0.0)
    sig_wide = max(va_wide - noise2, 0.0)
    if c_in > -1e8 and sig_in > 0.07 * (sig_wide + 1e-12):
        return 0.64 * c_in + 0.36 * c_wide
    return c_wide


def _central_value(p, quad):
    if quad:
        return (float(p[0] + 0.0825 * (p[3] + p[5])),
                float(p[6] + 0.0825 * (p[9] + p[11])))
    return float(p[0]), float(p[3])


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    R = A - G
    S = B - G

    R12 = R - nd.gaussian_filter(R, 12.0, mode='nearest')
    S12 = S - nd.gaussian_filter(S, 12.0, mode='nearest')
    R12 -= float(np.median(R12))
    S12 -= float(np.median(S12))

    Cb = nd.gaussian_filter(R12, 0.55, mode='nearest') - \
         nd.gaussian_filter(R12, 3.9, mode='nearest')
    Db = nd.gaussian_filter(S12, 0.55, mode='nearest') - \
         nd.gaussian_filter(S12, 3.9, mode='nearest')
    Cb -= float(np.median(Cb))
    Db -= float(np.median(Db))

    P = R12 - nd.gaussian_filter(R12, 5.5, mode='nearest')
    Q = S12 - nd.gaussian_filter(S12, 5.5, mode='nearest')
    P -= float(np.median(P))
    Q -= float(np.median(Q))

    noise = 1.4826 * float(np.median(np.abs(Cb))) + 1e-9
    noise2 = noise * noise

    Gbp = nd.gaussian_filter(G, 0.55, mode='nearest') - \
          nd.gaussian_filter(G, 4.0, mode='nearest')
    Gbp -= float(np.median(Gbp))
    madg = 1.4826 * float(np.median(np.abs(Gbp))) + 1e-9
    denm = max(3.2 * madg, 1e-9)
    fitmask = np.clip(1.0 / (1.0 + (Gbp / denm) ** 2), 0.25, 1.0)

    peak = float(np.percentile(Cb, 99.8))
    ratio = peak / noise
    if ratio < 7.0:
        fine_sg = 0.40
    elif ratio < 13.0:
        fine_sg = 0.31
    else:
        fine_sg = 0.23

    pyr = []
    for sg, iters, order in ((1.30, 4, 1),
                             (0.65, 4, 1),
                             (fine_sg, 4, 3)):
        af = nd.gaussian_filter(P, sg, mode='nearest')
        bf = nd.gaussian_filter(Q, sg, mode='nearest')
        pyr.append((af, bf, sg, iters, order))

    u_w, v_w = _corr_init(P, Q, crop=64, sig=10.0, R=9)
    u_l, v_l = _corr_init(Cb, Db, crop=48, sig=5.4, R=9)

    p_w0 = np.array([u_w, 0.0, 0.0, v_w, 0.0, 0.0], dtype=float)
    p_l0 = np.array([u_l, 0.0, 0.0, v_l, 0.0, 0.0], dtype=float)

    p_w = _fit_model(pyr, p_w0, sigw=9.6, quad=False, mask=fitmask, n=56)
    p_l = _fit_model(pyr, p_l0, sigw=5.7, quad=False, mask=fitmask, n=56)

    s_w = _score(Cb, Db, p_w, False, noise2)
    s_l = _score(Cb, Db, p_l, False, noise2)

    finite_l = np.isfinite(s_l) and s_l > -1e8
    finite_w = np.isfinite(s_w) and s_w > -1e8

    best_p = p_w
    best_s = -1e9
    sigw_best = 9.6

    if finite_l and finite_w:
        dist = np.hypot(p_l[0] - p_w[0], p_l[3] - p_w[3])
        if dist < 0.55 and abs(s_l - s_w) < 0.0015:
            temp = 0.0008
            wl = 1.0 / (1.0 + np.exp(-(s_l - s_w) / temp))
            p_mix = wl * p_l + (1.0 - wl) * p_w
            s_mix = _score(Cb, Db, p_mix, False, noise2)
            if np.isfinite(s_mix) and s_mix >= max(s_l, s_w) - 0.0006:
                best_p, best_s = p_mix, s_mix
                sigw_best = wl * 5.7 + (1.0 - wl) * 9.6
            elif s_l > s_w:
                best_p, best_s, sigw_best = p_l, s_l, 5.7
            else:
                best_p, best_s, sigw_best = p_w, s_w, 9.6
        elif s_l > s_w:
            best_p, best_s, sigw_best = p_l, s_l, 5.7
        else:
            best_p, best_s, sigw_best = p_w, s_w, 9.6
    elif finite_l:
        best_p, best_s, sigw_best = p_l, s_l, 5.7
    elif finite_w:
        best_p, best_s, sigw_best = p_w, s_w, 9.6

    sigw_q = float(np.clip(0.72 * sigw_best + 2.0, 6.2, 8.6))
    p_q = _fit_model(pyr, _to_quad(best_p), sigw=sigw_q,
                     quad=True, mask=fitmask, n=56, levels=pyr[1:])
    s_q = _score(Cb, Db, p_q, True, noise2)
    uq, vq = _central_value(p_q, True)
    ub, vb = _central_value(best_p, False)
    chosen_quad = False
    if (np.isfinite(s_q) and s_q > best_s + 0.0005 and
            abs(uq - ub) < 1.25 and abs(vq - vb) < 1.25):
        best_p, best_s, chosen_quad = p_q, s_q, True
        sigw_best = sigw_q

    p_s = _sym_refine(pyr, best_p, sigw=sigw_best,
                      quad=chosen_quad, mask=fitmask, n=56)
    s_s = _score(Cb, Db, p_s, chosen_quad, noise2)
    us, vs = _central_value(p_s, chosen_quad)
    ub, vb = _central_value(best_p, chosen_quad)
    if (np.isfinite(s_s) and s_s >= best_s - 0.00035 and
            abs(us - ub) < 1.25 and abs(vs - vb) < 1.25):
        u, v = us, vs
        p_final = p_s
    else:
        u, v = ub, vb
        p_final = best_p

    if np.isfinite(u) and np.isfinite(v) and abs(u) < 12.0 and abs(v) < 12.0:
        af, bf = pyr[-1][0], pyr[-1][1]
        sig_af = 1.4826 * float(np.median(np.abs(af - np.median(af)))) + 1e-9
        du, dv = _local_refine(af, bf, Cb, Db, p_final, chosen_quad,
                               fitmask, sig_af, noise2)
        u += du
        v += dv

    if (not np.isfinite(u)) or (not np.isfinite(v)) or \
            abs(u) > 12.0 or abs(v) > 12.0:
        u, v = u_w, v_w
    return float(u), float(v)
