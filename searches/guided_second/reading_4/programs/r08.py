import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.55, 0.55))


def _prep(I, G):
    H = np.asarray(I, float) - np.asarray(G, float)
    D = nd.gaussian_filter(H, 0.7, mode='nearest') - nd.gaussian_filter(H, 2.8, mode='nearest')
    vals = D.ravel()
    med = float(np.median(vals))
    sig = 1.4826 * float(np.median(np.abs(vals - med)))
    sig = max(sig, 1e-6)
    return np.maximum(D - 0.18 * sig, 0.0), sig


def _initial(a, b):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = 0.5 * (n - 1)
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 30.0 ** 2))
    aa = (a - np.median(a)) * w
    bb = (b - np.median(b)) * w
    if float(np.sum(aa * aa) + np.sum(bb * bb)) <= 1e-16:
        return 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    R = 10
    q = n // 2
    S = C[q - R:q + R + 1, q - R:q + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    du = _p3(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < 2 * R else 0.0
    dv = _p3(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < 2 * R else 0.0
    return float(np.clip(i - R + du, -10.0, 10.0)), float(np.clip(j - R + dv, -10.0, 10.0))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    PA, sigA = _prep(A, G)
    PB, sigB = _prep(B, G)

    if float(PA.sum() + PB.sum()) <= 1e-12:
        return 0.0, 0.0

    u0, v0 = _initial(PA, PB)
    if not (np.isfinite(u0) and np.isfinite(v0)):
        u0 = v0 = 0.0

    # Work on a central crop; FFT initialization still used the whole window.
    k0 = 8
    nw = 112
    Y, X = np.mgrid[k0:k0 + nw, k0:k0 + nw].astype(float)
    c = 63.5
    qx = (X - c) / 40.0
    qy = (Y - c) / 40.0

    # Six global quadratic modes plus nine localized Gaussian deformation modes.
    cols = [
        np.ones_like(X), qx, qy, qx * qx, qx * qy, qy * qy
    ]
    rbf_sigma = 14.0
    rbf_off = (-20.0, 0.0, 20.0)
    inv2s2 = 1.0 / (2.0 * rbf_sigma * rbf_sigma)
    for oy in rbf_off:
        for ox in rbf_off:
            cols.append(np.exp(-((X - (c + ox)) ** 2 + (Y - (c + oy)) ** 2) * inv2s2))

    Bfield = np.stack(cols, axis=-1)
    K = Bfield.shape[-1]
    Bflat = Bfield.reshape(-1, K)
    M = Bflat.shape[0]

    cu = np.zeros(K)
    cv = np.zeros(K)
    cu[0] = u0
    cv[0] = v0

    rr2 = (X - c) ** 2 + (Y - c) ** 2

    # (blur sigma, iterations, spatial weight sigma, max field step, interp order)
    stages = (
        (1.6, 5, 36.0, 2.0, 1),
        (0.7, 4, 30.0, 1.2, 1),
        (0.0, 5, 26.0, 0.8, 3),
    )

    for sg, iters, sw, maxstep, order in stages:
        if sg > 0.0:
            aa = nd.gaussian_filter(PA, sg, mode='nearest')
            bb = nd.gaussian_filter(PB, sg, mode='nearest')
        else:
            aa, bb = PA, PB

        w0 = np.exp(-rr2 / (2.0 * sw * sw)).reshape(-1)

        for _ in range(iters):
            U = (Bfield @ cu)
            V = (Bfield @ cv)
            U = np.clip(U, -12.0, 12.0)
            V = np.clip(V, -12.0, 12.0)

            yA = Y - 0.5 * V
            xA = X - 0.5 * U
            yB = Y + 0.5 * V
            xB = X + 0.5 * U

            Aw = nd.map_coordinates(aa, [yA, xA], order=order, mode='constant', cval=0.0)
            Bw = nd.map_coordinates(bb, [yB, xB], order=order, mode='constant', cval=0.0)

            ins = ((yA >= 1.0) & (yA <= 126.0) & (xA >= 1.0) & (xA <= 126.0) &
                   (yB >= 1.0) & (yB <= 126.0) & (xB >= 1.0) & (xB <= 126.0))
            insf = ins.reshape(-1).astype(float)

            gyA, gxA = np.gradient(Aw)
            gyB, gxB = np.gradient(Bw)
            gx = 0.5 * (gxA + gxB)
            gy = 0.5 * (gyA + gyB)
            r = Bw - Aw
            rf = r.reshape(-1)

            base = w0 * insf
            den = float(np.sum(base))
            if den <= 1e-12:
                continue
            sc = np.sqrt(max(float(np.sum(base * rf * rf)) / den, 1e-12))
            w = base / (1.0 + (rf / (2.0 * sc)) ** 2)
            if float(np.sum(w)) <= 1e-12:
                continue

            gxf = gx.reshape(-1)
            gyf = gy.reshape(-1)
            J = np.empty((M, 2 * K), float)
            J[:, :K] = Bflat * gxf[:, None]
            J[:, K:] = Bflat * gyf[:, None]
            Jw = J * np.sqrt(w)[:, None]
            H = Jw.T @ Jw
            tr = float(np.trace(H))
            if tr <= 1e-16:
                continue
            H += np.eye(2 * K) * (1.2e-4 * tr + 1e-12)
            rhs = J.T @ (w * rf)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]

            if not np.all(np.isfinite(dp)):
                continue

            dU = (Bflat @ dp[:K]).reshape(nw, nw)
            dV = (Bflat @ dp[K:]).reshape(nw, nw)
            maxmag = float(np.max(np.hypot(dU, dV)))
            scale = 1.0 if maxmag <= maxstep else maxstep / (maxmag + 1e-12)
            cu += scale * dp[:K]
            cv += scale * dp[K:]

            if maxmag * scale < 5e-4:
                break

    Uf = np.clip(Bfield @ cu, -12.0, 12.0)
    Vf = np.clip(Bfield @ cv, -12.0, 12.0)

    # Global pixels 59..68 correspond to crop indices 51..60.
    sl = slice(51, 61)
    u = float(np.mean(Uf[sl, sl]))
    v = float(np.mean(Vf[sl, sl]))

    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
