import numpy as np
from scipy import ndimage as nd


def _remove_background(X, G):
    X = np.asarray(X, float)
    G = np.asarray(G, float)
    xm = float(np.median(X))
    gm = float(np.median(G))
    x = (X - xm).ravel()
    g = (G - gm).ravel()

    gg = float(g @ g)
    if gg < 1e-8:
        alpha = 1.0
    else:
        alpha = float((g * x).sum() / (gg + 1e-12))
    alpha = float(np.clip(alpha, 0.2, 3.0))
    beta = 0.0

    for _ in range(3):
        r = x - alpha * g - beta
        mad = float(np.median(np.abs(r - np.median(r))))
        sig = 1.4826 * mad + 1e-6
        s = 2.2 * sig
        w = 1.0 / (1.0 + (r / s) ** 2)
        # Bright tracer particles are positive outliers.
        w *= np.where(r > 1.2 * sig,
                      1.0 / (1.0 + (r / (1.6 * sig)) ** 2), 1.0)

        sw = float(w.sum())
        sg = float((w * g).sum())
        sg2 = float((w * g * g).sum())
        sx = float((w * x).sum())
        sgx = float((w * g * x).sum())
        det = sw * sg2 - sg * sg
        scale = abs(sw * sg2) + abs(sg * sg) + 1e-30
        if det > 1e-10 * scale:
            na = (sw * sgx - sg * sx) / det
            nb = (sg2 * sx - sg * sgx) / det
            alpha = float(np.clip(na, 0.2, 3.0))
            beta = float(nb)

    bg = xm + alpha * (G - gm) + beta
    return X - bg


def _parabolic(l, m, r):
    den = l - 2.0 * m + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.75, 0.75))
    return 0.0


def _peak_shift(C):
    n = C.shape[0]
    c0 = n // 2
    R = 11
    sub = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j = c0 - R + jj
    i = c0 - R + ii
    peak = float(C[j, i])

    # Quadratic least-squares fit on the 3 x 3 neighbourhood.
    yy, xx = np.mgrid[-1:2, -1:2]
    xx = xx.ravel().astype(float)
    yy = yy.ravel().astype(float)
    Z = C[j - 1:j + 2, i - 1:i + 2].ravel()
    B = np.column_stack([np.ones(9), xx, yy, xx * xx, xx * yy, yy * yy])
    try:
        co = np.linalg.lstsq(B, Z, rcond=None)[0]
        b, c, d, e, f = co[1], co[2], co[3], co[4], co[5]
        H = np.array([[2.0 * d, e], [e, 2.0 * f]], float)
        det = float(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0])
        sx = sy = 0.0
        if d < 0.0 and f < 0.0 and det > 1e-14:
            q = np.linalg.solve(H, np.array([-b, -c], float))
            sx, sy = float(q[0]), float(q[1])
        if not (np.isfinite(sx) and np.isfinite(sy)) or abs(sx) > 0.9 or abs(sy) > 0.9:
            sx = _parabolic(C[j, i - 1], C[j, i], C[j, i + 1])
            sy = _parabolic(C[j - 1, i], C[j, i], C[j + 1, i])
    except Exception:
        sx = _parabolic(C[j, i - 1], C[j, i], C[j, i + 1])
        sy = _parabolic(C[j - 1, i], C[j, i], C[j + 1, i])

    sx = float(np.clip(sx, -0.85, 0.85))
    sy = float(np.clip(sy, -0.85, 0.85))
    du = float(i - c0) + sx
    dv = float(j - c0) + sy

    tmp = sub.copy()
    j0, j1 = max(0, jj - 2), min(sub.shape[0], jj + 3)
    i0, i1 = max(0, ii - 2), min(sub.shape[1], ii + 3)
    tmp[j0:j1, i0:i1] = -1e9
    second = float(tmp.max()) if tmp.size else -1e9
    med = float(np.median(C))
    sd = float(np.std(C)) + 1e-12
    quality = max(0.0, (peak - max(second, med)) / sd)

    if jj <= 0 or jj >= 2 * R or ii <= 0 or ii >= 2 * R:
        quality *= 0.05
    return du, dv, quality


def _weighted_median(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    if cw.size == 0 or cw[-1] <= 0.0:
        return float(np.median(v))
    k = int(np.searchsorted(cw, 0.5 * cw[-1]))
    k = min(max(k, 0), len(o) - 1)
    return float(v[o[k]])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    if n != 128:
        # The measurement fixes 128 x 128, but retain a safe fallback.
        n = A.shape[0]

    a = _remove_background(A, G)
    b = _remove_background(B, G)
    a -= np.median(a)
    b -= np.median(b)

    # Remove only slow residual illumination; keep 2-3 pixel particles intact.
    a = a - nd.gaussian_filter(a, 8.0)
    b = b - nd.gaussian_filter(b, 8.0)
    a = nd.gaussian_filter(a, 0.55)
    b = nd.gaussian_filter(b, 0.55)

    c = (n - 1) / 2.0
    Yg, Xg = np.mgrid[:n, :n].astype(float)
    R2 = (Xg - c) ** 2 + (Yg - c) ** 2

    fx = np.fft.fftfreq(n)[None, :]
    fy = np.fft.fftfreq(n)[:, None]
    fr = np.sqrt(fx * fx + fy * fy)
    Hband = np.exp(-((fr / 0.42) ** 4))
    Hband *= 1.0 - np.exp(-((fr / 0.018) ** 2))
    Hband[0, 0] = 0.0

    beta = 0.55
    results = []
    for sigma in (8.5, 12.0, 16.0):
        win = np.exp(-R2 / (2.0 * sigma * sigma))
        FA = np.fft.fft2(a * win)
        FB = np.fft.fft2(b * win)
        P = np.conj(FA) * FB
        mag = np.abs(P)
        medmag = float(np.median(mag)) + 1e-12
        eps = 1e-3 * medmag
        Pw = P / ((mag + eps) ** beta)
        C = np.fft.fftshift(np.fft.ifft2(Pw * Hband).real)
        du, dv, q = _peak_shift(C)
        base = np.sqrt(12.0 / sigma)
        w = base * (0.25 + min(q, 25.0))
        if np.isfinite(du) and np.isfinite(dv):
            results.append((du, dv, w, q))

    if not results:
        return 0.0, 0.0

    arr = np.asarray(results, float)
    uu, vv, ww = arr[:, 0], arr[:, 1], arr[:, 2]
    um = _weighted_median(uu, ww)
    vm = _weighted_median(vv, ww)
    dist = np.sqrt((uu - um) ** 2 + (vv - vm) ** 2)
    mult = 1.0 / (1.0 + (dist / 0.75) ** 2)
    wf = ww * mult
    sw = float(wf.sum()) + 1e-12
    u = float((wf * uu).sum() / sw)
    v = float((wf * vv).sum() / sw)

    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = float(um), float(vm)
    return float(np.clip(u, -11.5, 11.5)), float(np.clip(v, -11.5, 11.5))
