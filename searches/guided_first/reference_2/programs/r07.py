import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-14:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _corr_init(C, D, crop=64, sig=10.0, R=8):
    n0 = C.shape[0]
    st = (n0 - crop) // 2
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
    iy = min(max(iy, 1), 2 * R - 1)
    ix = min(max(ix, 1), 2 * R - 1)
    u = (ix - R) + _p3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1])
    v = (iy - R) + _p3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix])
    return float(u), float(v)


def _features(X, Y, quad):
    xf = (X - 63.5) / 10.0
    yf = (Y - 63.5) / 10.0
    one = np.ones_like(xf)
    if not quad:
        return np.stack([one, xf, yf], axis=-1), xf, yf
    return np.stack([one, xf, yf, xf * xf, xf * yf, yf * yf], axis=-1), xf, yf


def _fit_model(C, D, p0, n, levels, quad=False):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    Ffull, _, _ = _features(Xg, Yg, quad)
    F = Ffull.reshape(-1, Ffull.shape[-1])
    N = F.shape[0]
    m = F.shape[1]
    p = np.asarray(p0, dtype=float).copy()

    for sg, sigw, iters in levels:
        if sg > 0:
            af = nd.gaussian_filter(C, sg, mode='nearest')
            bf = nd.gaussian_filter(D, sg, mode='nearest')
        else:
            af, bf = C, D
        a = af[st:st + n, st:st + n]
        ay, ax = np.gradient(a)
        axf = ax.ravel()
        ayf = ay.ravel()

        rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
        w0 = np.exp(-rr / (2.0 * sigw * sigw)).ravel()
        order = 1 if sg > 0.5 else 3

        for _ in range(iters):
            pu = p[:m]
            pv = p[m:2 * m]
            U = (F @ pu).reshape(n, n)
            V = (F @ pv).reshape(n, n)
            yy = Yg + V
            xx = Xg + U
            bw = nd.map_coordinates(bf, [yy, xx], order=order, mode='nearest')
            gy, gx = np.gradient(bw)

            r = bw - a
            inside = ((yy >= 0.0) & (yy <= 127.0) &
                      (xx >= 0.0) & (xx <= 127.0)).ravel()
            wb = w0 * inside.astype(float)
            den = float(wb.sum())
            if den < 20.0:
                break
            rms = np.sqrt(float((wb * r.ravel() ** 2).sum()) / den) + 1e-9
            sc = max(rms, 1e-7)
            rob = 1.0 / (1.0 + (r.ravel() / (2.0 * sc)) ** 2)
            w = wb * rob

            gxf = 0.5 * (axf + gx.ravel())
            gyf = 0.5 * (ayf + gy.ravel())
            J = np.empty((N, 2 * m), dtype=float)
            J[:, :m] = gxf[:, None] * F
            J[:, m:] = gyf[:, None] * F

            Jw = J * w[:, None]
            H = J.T @ Jw
            rhs = -(J.T @ (w * r.ravel()))

            tr = float(np.trace(H)) / (2.0 * m) + 1e-12
            reg = 1e-5 * tr + 1e-12
            H[np.diag_indices(2 * m)] += reg

            if quad:
                lam = 0.020 * tr
                idx = [3, 4, 5, m + 3, m + 4, m + 5]
                for k in idx:
                    H[k, k] += lam
                    rhs[k] -= lam * p[k]

            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[m] = np.clip(dp[m], -1.2, 1.2)
            dp[1:3] = np.clip(dp[1:3], -0.5, 0.5)
            dp[m + 1:m + 3] = np.clip(dp[m + 1:m + 3], -0.5, 0.5)
            if quad:
                idx = [3, 4, 5, m + 3, m + 4, m + 5]
                dp[idx] = np.clip(dp[idx], -0.30, 0.30)

            p += dp
            if abs(dp[0]) + abs(dp[m]) < 5e-4:
                break

    return p


def _score(Cb, Db, p, quad=False):
    n = 80
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    Ffull, _, _ = _features(Xg, Yg, quad)
    m = Ffull.shape[-1]
    F = Ffull.reshape(-1, m)
    U = (F @ p[:m]).reshape(n, n)
    V = (F @ p[m:2 * m]).reshape(n, n)

    bw = nd.map_coordinates(Db, [Yg + V, Xg + U], order=3, mode='nearest')
    a = Cb[st:st + n, st:st + n]
    w = np.exp(-((Xg - 63.5) ** 2 + (Yg - 63.5) ** 2) / (2.0 * 11.0 * 11.0))
    sw = float(w.sum()) + 1e-12
    ma = float((w * a).sum()) / sw
    mb = float((w * bw).sum()) / sw
    da = a - ma
    db = bw - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-12 or vb < 1e-12:
        return -1e9
    cc = float((w * da * db).sum()) / np.sqrt(va * vb)
    if not np.isfinite(cc):
        return -1e9
    return cc


def _to_quad(p):
    return np.concatenate([p[:3], np.zeros(3), p[3:6], np.zeros(3)])


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Remove camera background and very slow illumination residual, retaining particles.
    P = A - G
    Q = B - G
    P = P - nd.gaussian_filter(P, 12.0, mode='nearest')
    Q = Q - nd.gaussian_filter(Q, 12.0, mode='nearest')
    P -= np.median(P)
    Q -= np.median(Q)

    # Particle-scale representation used only for validating candidate registrations.
    Cb = nd.gaussian_filter(P, 0.55, mode='nearest') - nd.gaussian_filter(P, 4.0, mode='nearest')
    Db = nd.gaussian_filter(Q, 0.55, mode='nearest') - nd.gaussian_filter(Q, 4.0, mode='nearest')
    Cb -= np.median(Cb)
    Db -= np.median(Db)

    uq, vq = _corr_init(P, Q, crop=64, sig=10.0)
    ur, vr = _corr_init(A, B, crop=48, sig=8.0)

    p_init_a = np.array([uq, 0.0, 0.0, vq, 0.0, 0.0], dtype=float)
    p_init_b = np.array([ur, 0.0, 0.0, vr, 0.0, 0.0], dtype=float)

    lev_f = ((1.4, 10.0, 4), (0.75, 8.5, 4), (0.25, 8.0, 4))
    lev_r = ((1.5, 6.0, 4), (0.8, 7.0, 4), (0.0, 7.0, 4))

    candidates = []
    pa = _fit_model(P, Q, p_init_a, 64, lev_f, quad=False)
    candidates.append(pa)
    pb = _fit_model(P, Q, p_init_b, 64, lev_f, quad=False)
    candidates.append(pb)
    pc = _fit_model(A, B, p_init_b, 48, lev_r, quad=False)
    candidates.append(pc)

    scores = [_score(Cb, Db, p, quad=False) for p in candidates]
    ib = int(np.argmax(scores))
    best = candidates[ib]
    best_score = scores[ib]

    # Try a locally curved model, but keep it only if it clearly improves particle alignment.
    pq = _fit_model(P, Q, _to_quad(best), 64,
                    ((0.75, 9.0, 4), (0.25, 8.0, 5)), quad=True)
    sq = _score(Cb, Db, pq, quad=True)
    use_quad = False
    if (np.isfinite(sq) and sq > best_score + 0.0008 and
            abs(pq[0] - best[0]) < 1.0 and abs(pq[6] - best[3]) < 1.0):
        use_quad = True

    if use_quad:
        u = float(pq[0] + 0.0825 * (pq[3] + pq[5]))
        v = float(pq[6] + 0.0825 * (pq[9] + pq[11]))
    else:
        u = float(best[0])
        v = float(best[3])

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 12.0 or abs(v) > 12.0:
        u, v = ur, vr
    return u, v
