import numpy as np
from scipy import ndimage as nd


def _par(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _find_peak(F, R):
    n = F.shape[0]
    Fs = np.fft.fftshift(F)
    c = n // 2
    sub = Fs[c - R:c + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    jp, ip = c - R + j, c - R + i
    pk = Fs[jp, ip]
    med = np.median(sub)
    mad = np.median(np.abs(sub - med)) + 1e-12
    if pk <= med + 1e-12:
        return 0.0, 0.0, 0.0
    q = float((pk - med) / (1.4826 * mad))
    if j == 0 or j == 2 * R or i == 0 or i == 2 * R:
        q = 0.0
    du = _par(Fs[jp, ip - 1], pk, Fs[jp, ip + 1])
    dv = _par(Fs[jp - 1, ip], pk, Fs[jp + 1, ip])
    return (ip - c) + du, (jp - c) + dv, q


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Remove camera-side background and a residual broad illumination component.
    C = A - G
    D = B - G
    C = C - nd.gaussian_filter(C, 5.0)
    D = D - nd.gaussian_filter(D, 5.0)

    C = C - C.mean()
    D = D - D.mean()
    C = C / (np.sqrt(np.mean(C * C)) + 1e-9)
    D = D / (np.sqrt(np.mean(D * D)) + 1e-9)

    Cs = nd.gaussian_filter(C, 0.7)
    Ds = nd.gaussian_filter(D, 0.7)

    # Centre-weighted global correlation for the initial translation.
    n = 128
    yy, xx = np.mgrid[:n, :n]
    cx0 = (n - 1) / 2.0
    rad2 = (xx - cx0) ** 2 + (yy - cx0) ** 2
    wa = np.exp(-rad2 / (2.0 * 20.0 ** 2))
    wb = np.exp(-rad2 / (2.0 * 35.0 ** 2))
    ca = Cs * wa
    db = Ds * wb
    ca -= ca.mean()
    db -= db.mean()
    F = np.fft.ifft2(np.conj(np.fft.fft2(ca)) * np.fft.fft2(db)).real
    ug, vg, qg = _find_peak(F, 10)
    if qg < 2.0:
        ug = vg = 0.0
    qmax = qg

    # A few local correlations initialise the shear/vorticity gradient.
    W = 48
    hh, ww = np.mgrid[:W, :W]
    gw = np.exp(-((ww - 23.5) ** 2 + (hh - 23.5) ** 2) / (2.0 * 14.0 ** 2))
    pts = []
    for dx, dy in ((0, 0), (20, 0), (-20, 0), (0, 20), (0, -20)):
        sx = 40 + dx
        sy = 40 + dy
        pa = Cs[sy:sy + W, sx:sx + W] * gw
        pb = Ds[sy:sy + W, sx:sx + W] * gw
        pa -= pa.mean()
        pb -= pb.mean()
        Fp = np.fft.ifft2(np.conj(np.fft.fft2(pa)) * np.fft.fft2(pb)).real
        u, v, q = _find_peak(Fp, 10)
        qmax = max(qmax, q)
        if q > 4.5 and abs(u) < 9.5 and abs(v) < 9.5:
            pts.append((dx, dy, u, v, q))

    p = np.array([ug, 0.0, 0.0, vg, 0.0, 0.0], dtype=float)

    if len(pts) >= 3:
        P = np.array(pts, dtype=float)
        Xmat = np.column_stack([
            np.ones(len(P)),
            P[:, 0] / 20.0,
            P[:, 1] / 20.0
        ])
        Vals = P[:, 2:4]
        basew = np.clip(P[:, 4] / 8.0, 0.25, 2.0)
        basew *= np.exp(-(P[:, 0] ** 2 + P[:, 1] ** 2) / (2.0 * 28.0 ** 2))
        wgt = basew.copy()
        beta = None
        for _ in range(3):
            H = Xmat.T @ (wgt[:, None] * Xmat)
            swgt = np.sum(wgt) + 1e-9
            H += np.diag([1e-6 * swgt, 0.005 * swgt, 0.005 * swgt])
            try:
                beta = np.linalg.solve(H, Xmat.T @ (wgt[:, None] * Vals))
            except np.linalg.LinAlgError:
                beta = np.linalg.lstsq(H, Xmat.T @ (wgt[:, None] * Vals), rcond=None)[0]
            res = Vals - Xmat @ beta
            rr = np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2)
            sc = np.sqrt(np.sum(wgt * rr * rr) / swgt) + 0.25
            wgt = basew / (1.0 + (rr / (2.0 * sc)) ** 2)
        if beta is not None:
            p[0] = np.clip(beta[0, 0], -11.0, 11.0)
            p[3] = np.clip(beta[0, 1], -11.0, 11.0)
            p[1] = np.clip(beta[1, 0] * 0.5, -3.0, 3.0)
            p[2] = np.clip(beta[2, 0] * 0.5, -3.0, 3.0)
            p[4] = np.clip(beta[1, 1] * 0.5, -3.0, 3.0)
            p[5] = np.clip(beta[2, 1] * 0.5, -3.0, 3.0)

    # Robust multi-scale affine registration over a wide central context.
    N = 96
    k = (128 - N) // 2
    Ac = C[k:k + N, k:k + N]
    Bc = D[k:k + N, k:k + N]
    Y, X = np.mgrid[:N, :N].astype(float)
    c = (N - 1) / 2.0
    xn = (X - c) / 10.0
    yn = (Y - c) / 10.0
    rad2c = (X - c) ** 2 + (Y - c) ** 2

    if qmax < 6.0:
        schedule = ((1.8, 20.0, 6), (1.1, 15.0, 5), (0.7, 12.0, 6))
    else:
        schedule = ((1.2, 18.0, 6), (0.7, 13.5, 5), (0.4, 10.5, 5))

    for sg, sigw, its in schedule:
        a = nd.gaussian_filter(Ac, sg) if sg > 0 else Ac
        b = nd.gaussian_filter(Bc, sg) if sg > 0 else Bc
        ay, ax = np.gradient(a)
        bcoef = nd.spline_filter(b, order=3, mode='nearest')
        w0 = np.exp(-rad2c / (2.0 * sigw * sigw))

        for _ in range(its):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            yy2 = Y + V
            xx2 = X + U
            bw = nd.map_coordinates(
                bcoef, [yy2, xx2], order=3, mode='nearest', prefilter=False
            )
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            ins = ((yy2 >= 0.0) & (yy2 <= N - 1.0) &
                   (xx2 >= 0.0) & (xx2 <= N - 1.0))
            wbase = w0 * ins
            sw0 = np.sum(wbase) + 1e-9
            rmean = np.sum(wbase * r) / sw0
            rr = r - rmean
            sc = np.sqrt(np.sum(wbase * rr * rr) / sw0) + 1e-8
            w = wbase / (1.0 + (rr / (2.0 * sc)) ** 2)

            J = np.stack([
                gx, gx * xn, gx * yn,
                gy, gy * xn, gy * yn,
                np.ones_like(r)
            ], axis=-1).reshape(-1, 7)
            wf = w.ravel()
            H = J.T @ (J * wf[:, None])
            gvec = J.T @ (wf * r.ravel())
            lam = 1e-4 * np.trace(H[:6, :6]) + 1e-12
            for d in range(6):
                H[d, d] += lam
            H[6, 6] += 1e-9

            try:
                sol = np.linalg.solve(H, gvec)
            except np.linalg.LinAlgError:
                sol = np.linalg.lstsq(H, gvec, rcond=None)[0]
            dp = -sol[:6]
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[3] = np.clip(dp[3], -1.2, 1.2)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.6, 0.6)
            p += dp

            p[0] = np.clip(p[0], -11.0, 11.0)
            p[3] = np.clip(p[3], -11.0, 11.0)
            p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -3.0, 3.0)

            if np.max(np.abs(dp)) < 2e-4:
                break

    return float(p[0]), float(p[3])
