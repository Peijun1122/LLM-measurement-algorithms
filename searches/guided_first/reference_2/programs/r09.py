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


def _global_fit(C, D, mask, u0, v0):
    n = 56
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    xf = (Xg - 63.5) / 10.0
    yf = (Yg - 63.5) / 10.0
    F = np.stack([np.ones_like(xf), xf, yf], axis=-1).reshape(-1, 3)
    N = F.shape[0]
    maskc = mask[st:st + n, st:st + n]
    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)
    levels = ((1.45, 10.0, 3), (0.65, 8.8, 3), (0.25, 8.0, 3))

    for sg, sigw, iters in levels:
        af = nd.gaussian_filter(C, sg, mode='nearest')
        bf = nd.gaussian_filter(D, sg, mode='nearest')
        a = af[st:st + n, st:st + n]
        ay, ax = np.gradient(a)
        w0 = (np.exp(-rr / (2.0 * sigw * sigw)) * maskc).ravel()
        axf = ax.ravel()
        ayf = ay.ravel()
        order = 1 if sg > 0.55 else 3

        for _ in range(iters):
            U = (F @ p[:3]).reshape(n, n)
            V = (F @ p[3:]).reshape(n, n)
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
            rf = r.ravel()
            rms = np.sqrt(float((wb * rf * rf).sum()) / den) + 1e-9
            w = wb / (1.0 + (rf / (2.25 * rms)) ** 2)

            gxf = 0.5 * (axf + gx.ravel())
            gyf = 0.5 * (ayf + gy.ravel())
            J = np.empty((N, 6), dtype=float)
            J[:, :3] = gxf[:, None] * F
            J[:, 3:] = gyf[:, None] * F
            Jw = J * w[:, None]
            H = J.T @ Jw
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
            dp[1:3] = np.clip(dp[1:3], -0.5, 0.5)
            dp[4:6] = np.clip(dp[4:6], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 5e-4:
                break
    return p


def _dense_refine(C, D, mask, p, snr):
    n = 80
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    xf = (Xg - 63.5) / 10.0
    yf = (Yg - 63.5) / 10.0
    U = p[0] + p[1] * xf + p[2] * yf
    V = p[3] + p[4] * xf + p[5] * yf

    maskc = mask[st:st + n, st:st + n]
    # sg, local window sigma, iterations, update clip
    levels = (
        (3.0, 11.0, 4, 1.8),
        (1.7, 8.5, 4, 1.3),
        (0.9, 6.5, 3, 1.0),
        (0.42, 5.2, 3, 0.75),
    )
    last_htrace = None
    last_mean = 1e-12

    for sg, sigw, iters, clipv in levels:
        af = nd.gaussian_filter(C, sg, mode='nearest')
        bf = nd.gaussian_filter(D, sg, mode='nearest')
        a = af[st:st + n, st:st + n]
        ay, ax = np.gradient(a)
        order = 3 if sg < 0.55 else 1
        trunc = 2.0 if sigw > 7.0 else 2.5

        for _ in range(iters):
            yy = Yg + V
            xx = Xg + U
            bw = nd.map_coordinates(bf, [yy, xx], order=order, mode='nearest')
            gyb, gxb = np.gradient(bw)
            gx = 0.5 * (ax + gxb)
            gy = 0.5 * (ay + gyb)
            r = bw - a

            inside = ((yy >= 0.0) & (yy <= 127.0) &
                      (xx >= 0.0) & (xx <= 127.0))
            base = maskc * inside.astype(float)
            valid = base > 0.05
            if np.count_nonzero(valid) < 30:
                break
            q = float(np.percentile(np.abs(r[valid]), 80.0))
            scale = max(q, 1e-7)
            rob = 1.0 / (1.0 + (r / (2.8 * scale)) ** 2)
            w = base * rob

            hxx = nd.gaussian_filter(w * gx * gx, sigw, mode='nearest',
                                     truncate=trunc)
            hxy = nd.gaussian_filter(w * gx * gy, sigw, mode='nearest',
                                     truncate=trunc)
            hyy = nd.gaussian_filter(w * gy * gy, sigw, mode='nearest',
                                     truncate=trunc)
            bx = nd.gaussian_filter(w * gx * r, sigw, mode='nearest',
                                    truncate=trunc)
            by = nd.gaussian_filter(w * gy * r, sigw, mode='nearest',
                                    truncate=trunc)

            htrace = hxx + hyy
            last_htrace = htrace
            last_mean = float(np.mean(htrace[base > 0.5])) + 1e-12
            # Empty/noisy regions have small tensor and shrink to the global field.
            lam = 0.13 * last_mean + 1e-12
            Hxx = hxx + lam
            Hyy = hyy + lam
            det = Hxx * Hyy - hxy * hxy
            det = np.where(np.abs(det) < 1e-18, 1e-18, det)

            du = -(Hyy * bx - hxy * by) / det
            dv = (hxy * bx - Hxx * by) / det
            du = np.clip(du, -clipv, clipv)
            dv = np.clip(dv, -clipv, clipv)
            bad = (~np.isfinite(du)) | (~np.isfinite(dv))
            du[bad] = 0.0
            dv[bad] = 0.0
            U += du
            V += dv

    lo = n // 2 - 5
    hi = n // 2 + 5
    ud = float(U[lo:hi, lo:hi].mean())
    vd = float(V[lo:hi, lo:hi].mean())

    # Confidence of local support averaged over a slightly larger central patch.
    if last_htrace is not None:
        c0 = n // 2 - 10
        c1 = n // 2 + 10
        hc = float(np.mean(last_htrace[c0:c1, c0:c1]))
        conf = hc / (0.45 * last_mean + 1e-12)
        conf = float(np.clip(conf, 0.0, 1.0))
    else:
        conf = 0.0

    return ud, vd, conf


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Remove the fixed camera background and retain the 2-3 px particle band.
    P = A - G
    Q = B - G
    C = nd.gaussian_filter(P, 0.55, mode='nearest') - \
        nd.gaussian_filter(P, 3.9, mode='nearest')
    D = nd.gaussian_filter(Q, 0.55, mode='nearest') - \
        nd.gaussian_filter(Q, 3.9, mode='nearest')
    C -= np.median(C)
    D -= np.median(D)

    # Suppress camera-side sharp structures using the background image G.
    bg = nd.gaussian_filter(G, 0.60, mode='nearest') - \
        nd.gaussian_filter(G, 4.0, mode='nearest')
    bgm = bg - np.median(bg)
    madg = 1.4826 * float(np.median(np.abs(bgm))) + 1e-12
    sd = float(np.std(C)) + 1e-12
    den = max(2.5 * madg, 0.05 * sd, 1e-9)
    mask = np.clip(1.0 / (1.0 + (bgm / den) ** 2), 0.05, 1.0)

    # Particle signal-to-noise estimate, used only to damp dense refinement
    # when the recording is very dim/noisy.
    noise = 1.4826 * float(np.median(np.abs(C - np.median(C)))) + 1e-9
    snr = float(np.percentile(C, 99.5)) / noise

    u0, v0 = _corr_init(C * mask, D * mask, crop=64, sig=10.0, R=9)
    p = _global_fit(C, D, mask, u0, v0)
    ug, vg = float(p[0]), float(p[3])

    if (not np.isfinite(ug)) or (not np.isfinite(vg)):
        ug, vg = u0, v0

    if snr < 1.4:
        return ug, vg

    ud, vd, conf = _dense_refine(C, D, mask, p, snr)

    # Blend according to both local gradient support and image-particle SNR.
    a_snr = float(np.clip((snr - 1.3) / 2.2, 0.0, 1.0))
    alpha = float(np.clip(0.25 + 0.75 * conf, 0.0, 1.0)) * a_snr
    if (not np.isfinite(ud)) or (not np.isfinite(vd)) or \
            abs(ud - ug) > 9.0 or abs(vd - vg) > 9.0:
        alpha = 0.0

    u = (1.0 - alpha) * ug + alpha * ud
    v = (1.0 - alpha) * vg + alpha * vd

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 12.0 or abs(v) > 12.0:
        u, v = u0, v0
    return float(u), float(v)
