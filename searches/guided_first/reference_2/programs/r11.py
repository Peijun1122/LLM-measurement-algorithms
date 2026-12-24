import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-14:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _corr_init(C, D, crop=64, sig=10.0, R=9):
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
    iy = int(min(max(iy, 1), 2 * R - 1))
    ix = int(min(max(ix, 1), 2 * R - 1))
    u = (ix - R) + _p3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1])
    v = (iy - R) + _p3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix])
    return float(u), float(v)


def _affine_fit(C, D, mask, u0, v0):
    n = 56
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    xf = (Xg - 63.5) / 10.0
    yf = (Yg - 63.5) / 10.0
    F = np.stack([np.ones_like(xf), xf, yf], axis=-1).reshape(-1, 3)
    maskc = mask[st:st + n, st:st + n]
    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)

    for sg, sigw, iters in ((1.20, 9.0, 3), (0.45, 8.2, 3)):
        af = nd.gaussian_filter(C, sg, mode='nearest')
        bf = nd.gaussian_filter(D, sg, mode='nearest')
        a = af[st:st + n, st:st + n]
        ay, ax = np.gradient(a)
        axf = ax.ravel()
        ayf = ay.ravel()
        w0 = np.exp(-rr / (2.0 * sigw * sigw)) * maskc
        order = 1 if sg > 0.6 else 3

        for _ in range(iters):
            U = (F @ p[:3]).reshape(n, n)
            V = (F @ p[3:]).reshape(n, n)
            yy = Yg + V
            xx = Xg + U
            bw = nd.map_coordinates(bf, [yy, xx], order=order, mode='nearest')
            gy, gx = np.gradient(bw)
            r = bw - a
            inside = ((yy >= 0.0) & (yy <= 127.0) &
                      (xx >= 0.0) & (xx <= 127.0)).astype(float)
            base = (w0 * inside).ravel()
            den = float(base.sum())
            if den < 20.0:
                break
            rf = r.ravel()
            rms = np.sqrt(float((base * rf * rf).sum()) / den) + 1e-9
            w = base / (1.0 + (rf / (2.6 * rms)) ** 2)

            gxf = 0.5 * (axf + gx.ravel())
            gyf = 0.5 * (ayf + gy.ravel())
            J = np.empty((n * n, 6), dtype=float)
            J[:, :3] = gxf[:, None] * F
            J[:, 3:] = gyf[:, None] * F
            H = J.T @ (J * w[:, None])
            rhs = -(J.T @ (w * rf))
            tr = float(np.trace(H)) / 6.0 + 1e-12
            H[np.diag_indices(6)] += 1e-5 * tr + 1e-12
            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[3] = np.clip(dp[3], -1.2, 1.2)
            dp[1:3] = np.clip(dp[1:3], -0.45, 0.45)
            dp[4:6] = np.clip(dp[4:6], -0.45, 0.45)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 5e-4:
                break
    return p


def _nbr(z):
    zz = np.pad(z, 1, mode='edge')
    return 0.25 * (zz[:-2, 1:-1] + zz[2:, 1:-1] +
                   zz[1:-1, :-2] + zz[1:-1, 2:])


def _variational_refine(P, Q, mask, U, V, X, Y):
    # Robust global optical flow: IRLS intensity data term + harmonic smoothness.
    levels = (
        (1.15, 0.70, 4, 1.30, 1),
        (0.55, 0.32, 4, 0.90, 3),
        (0.22, 0.16, 3, 0.60, 3),
    )
    U = U.copy()
    V = V.copy()

    for sg, alpha, outer, clipv, order in levels:
        af = nd.gaussian_filter(P, sg, mode='nearest')
        bf = nd.gaussian_filter(Q, sg, mode='nearest')
        ay, ax = np.gradient(af)

        for _ in range(outer):
            yy = Y + V
            xx = X + U
            qw = nd.map_coordinates(bf, [yy, xx], order=order, mode='nearest')
            gyb, gxb = np.gradient(qw)
            gx = 0.5 * (ax + gxb)
            gy = 0.5 * (ay + gyb)
            r = qw - af

            inside = ((yy >= 0.0) & (yy <= 127.0) &
                      (xx >= 0.0) & (xx <= 127.0)).astype(float)
            base = mask * inside
            den = float(base.sum())
            if den < 100.0:
                break
            rms = np.sqrt(float((base * r * r).sum()) / den) + 1e-9
            w = base / (1.0 + (r / (2.6 * rms)) ** 2)

            trmean = float((w * (gx * gx + gy * gy)).sum()) / \
                     (float(w.sum()) + 1e-12)
            lam = alpha * trmean + 1e-9

            gxx = w * gx * gx
            gyy = w * gy * gy
            gxy = w * gx * gy
            bx = w * gx * r
            by = w * gy * r
            A = gxx + 4.0 * lam
            B = gyy + 4.0 * lam
            C = gxy
            det = A * B - C * C + 1e-15

            dU = np.zeros_like(U)
            dV = np.zeros_like(V)
            for _ in range(4):
                au = _nbr(dU)
                av = _nbr(dV)
                ru = -bx + 4.0 * lam * au
                rv = -by + 4.0 * lam * av
                nu = (B * ru - C * rv) / det
                nv = (A * rv - C * ru) / det
                bad = (~np.isfinite(nu)) | (~np.isfinite(nv))
                nu[bad] = 0.0
                nv[bad] = 0.0
                dU = np.clip(nu, -clipv, clipv)
                dV = np.clip(nv, -clipv, clipv)

            U += dU
            V += dV
            U = np.clip(U, -11.0, 11.0)
            V = np.clip(V, -11.0, 11.0)

    return U, V


def _score(Cb, Db, U, V):
    n = 72
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    Uc = U[st:st + n, st:st + n]
    Vc = V[st:st + n, st:st + n]
    bw = nd.map_coordinates(Db, [Yg + Vc, Xg + Uc],
                            order=3, mode='nearest')
    a = Cb[st:st + n, st:st + n]
    w = np.exp(-((Xg - 63.5) ** 2 + (Yg - 63.5) ** 2) / (2.0 * 10.0 * 10.0))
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
    return cc if np.isfinite(cc) else -1e9


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    P = A - G
    Q = B - G
    P = P - nd.gaussian_filter(P, 12.0, mode='nearest')
    Q = Q - nd.gaussian_filter(Q, 12.0, mode='nearest')
    P -= np.median(P)
    Q -= np.median(Q)

    Cb = nd.gaussian_filter(P, 0.55, mode='nearest') - \
         nd.gaussian_filter(P, 4.0, mode='nearest')
    Db = nd.gaussian_filter(Q, 0.55, mode='nearest') - \
         nd.gaussian_filter(Q, 4.0, mode='nearest')
    Cb -= np.median(Cb)
    Db -= np.median(Db)

    # Down-weight camera-side structures visible in the median background.
    bg = nd.gaussian_filter(G, 0.60, mode='nearest') - \
         nd.gaussian_filter(G, 4.0, mode='nearest')
    bgm = bg - np.median(bg)
    madg = 1.4826 * float(np.median(np.abs(bgm))) + 1e-12
    sd = float(np.std(Cb)) + 1e-12
    den = max(2.5 * madg, 0.05 * sd, 1e-9)
    mask = np.clip(1.0 / (1.0 + (bgm / den) ** 2), 0.05, 1.0)

    u0, v0 = _corr_init(P * mask, Q * mask, crop=64, sig=10.0, R=9)
    p = _affine_fit(P, Q, mask, u0, v0)

    Y, X = np.mgrid[:128, :128].astype(float)
    xf = (X - 63.5) / 10.0
    yf = (Y - 63.5) / 10.0
    U0 = p[0] + p[1] * xf + p[2] * yf
    V0 = p[3] + p[4] * xf + p[5] * yf

    U, V = _variational_refine(P, Q, mask, U0, V0, X, Y)

    u_g, v_g = float(p[0]), float(p[3])
    u_r = float(U[59:69, 59:69].mean())
    v_r = float(V[59:69, 59:69].mean())

    s_g = _score(Cb, Db, U0, V0)
    s_r = _score(Cb, Db, U, V)

    ok = (np.isfinite(u_r) and np.isfinite(v_r) and
          abs(u_r - u_g) < 4.0 and abs(v_r - v_g) < 4.0 and
          np.isfinite(s_r) and s_r > s_g + 0.00015)
    if ok:
        u, v = u_r, v_r
    else:
        u, v = u_g, v_g

    if (not np.isfinite(u)) or (not np.isfinite(v)) or \
            abs(u) > 12.0 or abs(v) > 12.0:
        u, v = u0, v0
    return float(u), float(v)
