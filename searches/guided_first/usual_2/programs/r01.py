import numpy as np

def _subpix_peak(C, R=10):
    n = C.shape[0]
    z = n // 2
    S = C[z - R:z + R + 1, z - R:z + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j = z - R + jj
    i = z - R + ii
    peak = C[j, i]

    def off(l, c, r):
        vals = np.array([l, c, r], float)
        if np.all(vals > 1e-12):
            q = np.log(vals)
        else:
            q = vals
        den = q[0] - 2.0 * q[1] + q[2]
        if abs(den) < 1e-12 or not np.isfinite(den):
            return 0.0
        o = 0.5 * (q[0] - q[2]) / den
        if not np.isfinite(o):
            return 0.0
        return float(np.clip(o, -0.5, 0.5))

    ox = off(C[j, i - 1], C[j, i], C[j, i + 1])
    oy = off(C[j - 1, i], C[j, i], C[j + 1, i])
    u = (i - z) + ox
    v = (j - z) + oy
    return u, v, peak

def _local_vec(sa, sb, win):
    a = sa - sa.mean()
    b = sb - sb.mean()
    a = a * win
    b = b * win
    FA = np.fft.fft2(a)
    FB = np.fft.fft2(b)
    C = np.fft.ifft2(np.conj(FA) * FB).real
    C = np.fft.fftshift(C)
    u, v, peak = _subpix_peak(C, 10)
    med = np.median(C)
    sd = np.std(C) + 1e-12
    snr = (peak - med) / sd
    return u, v, snr

def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    SA = A - G
    SB = B - G

    W = 32
    h = W // 2
    w1 = np.hanning(W)
    win = np.outer(w1, w1)
    centers = np.arange(16, 113, 16)  # 16 ... 112, patch centre at c-0.5

    xs = []
    ys = []
    us = []
    vs = []
    ww = []

    for cy in centers:
        for cx in centers:
            y0, x0 = cy - h, cx - h
            pa = SA[y0:y0 + W, x0:x0 + W]
            pb = SB[y0:y0 + W, x0:x0 + W]
            u, v, snr = _local_vec(pa, pb, win)

            # grid coordinates relative to the image centre (63.5, 63.5), scaled by 32
            x = (cx - 64.0) / 32.0
            y = (cy - 64.0) / 32.0
            spatial = np.exp(-(x * x + y * y) / (2.0 * 1.2 * 1.2))
            quality = np.clip(snr / 4.0, 0.05, 2.0)

            xs.append(x)
            ys.append(y)
            us.append(u)
            vs.append(v)
            ww.append(spatial * quality)

    xs = np.asarray(xs)
    ys = np.asarray(ys)
    us = np.asarray(us)
    vs = np.asarray(vs)
    base = np.asarray(ww)

    F = np.column_stack([
        np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys
    ])

    w = base.copy()
    cu = np.zeros(6)
    cv = np.zeros(6)

    for _ in range(5):
        H = F.T @ (F * w[:, None])
        H += np.eye(6) * (1e-6 * np.trace(H) + 1e-12)
        cu = np.linalg.solve(H, F.T @ (w * us))
        cv = np.linalg.solve(H, F.T @ (w * vs))
        ru = F @ cu - us
        rv = F @ cv - vs
        r = np.hypot(ru, rv)
        medr = np.median(r)
        scale = max(1.0, 1.4826 * medr)
        w = base / (1.0 + (r / (2.5 * scale)) ** 2)

    # Effective variance of the patch correlation kernel (approximately w^2).
    t = np.arange(W, dtype=float) - (W - 1) / 2.0
    wp = w1 * w1
    var_patch = float(np.sum(wp * t * t) / np.sum(wp))  # px^2

    # Variance of a uniform 10x10 block is (10^2 - 1)/12 = 8.25 px^2.
    var_target = 8.25
    delta = (var_target - var_patch) / (32.0 * 32.0)

    u0 = cu[0] + (cu[3] + cu[5]) * delta
    v0 = cv[0] + (cv[3] + cv[5]) * delta
    return float(u0), float(v0)
