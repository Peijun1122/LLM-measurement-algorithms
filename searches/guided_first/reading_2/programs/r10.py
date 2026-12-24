import numpy as np
from scipy import ndimage as nd


def _parabola(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _corr_peak(c, mid, R):
    sub = c[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    jj = mid - R + j
    ii = mid - R + i
    pk = float(c[jj, ii])
    if pk <= 0.0:
        return 0.0, 0.0, pk, False
    if j == 0 or j == sub.shape[0] - 1 or i == 0 or i == sub.shape[1] - 1:
        return float(i - R), float(j - R), pk, False
    dx = _parabola(c[jj, ii - 1], c[jj, ii], c[jj, ii + 1])
    dy = _parabola(c[jj - 1, ii], c[jj, ii], c[jj + 1, ii])
    u = float(i - R) + dx
    v = float(j - R) + dy
    ok = (abs(u) <= 9.3) and (abs(v) <= 9.3)
    return u, v, pk, ok


def _fallback(a, b):
    n = a.shape[0]
    c0 = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.outer(np.hanning(n), np.hanning(n))
    ob = np.exp(-((X - c0) ** 2 + (Y - c0) ** 2) / (2.0 * 13.0 * 13.0))
    aa = (a - a.mean()) * w * ob
    bb = (b - b.mean()) * w * ob
    c = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    mid = n // 2
    R = 10
    u, v, _, ok = _corr_peak(c, mid, R)
    if not ok:
        sub = c[mid - R:mid + R + 1, mid - R:mid + R + 1]
        j, i = np.unravel_index(np.argmax(sub), sub.shape)
        u, v = float(i - R), float(j - R)
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def _solve_weighted(Bm, D, W, lam):
    H = Bm.T @ (Bm * W[:, None])
    rhs = Bm.T @ (W[:, None] * D)
    tr = float(np.trace(H)) + 1e-12
    H = H + np.diag(lam * tr * np.array([0.0, 1.0, 1.0, 4.0, 4.0, 4.0])) + np.eye(6) * 1e-10
    try:
        return np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(H, rhs, rcond=None)[0]


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Background-subtracted particle fields.  Light smoothing suppresses
    # pixel noise without merging the 2-3 pixel particles.
    fa = nd.gaussian_filter(A - G, 0.55, mode='nearest')
    fb = nd.gaussian_filter(B - G, 0.55, mode='nearest')

    Np = 24
    R = 10
    win = np.outer(np.hanning(Np), np.hanning(Np))
    mid = Np // 2

    offsets = (-18, -12, -6, 0, 6, 12, 18)
    rows = []
    us = []
    vs = []
    qs = []

    for oy in offsets:
        for ox in offsets:
            # Patch is centred on (63.5 + ox, 63.5 + oy).
            x0 = 52 + ox
            y0 = 52 + oy
            if x0 < 0 or y0 < 0 or x0 + Np > 128 or y0 + Np > 128:
                continue
            pa = fa[y0:y0 + Np, x0:x0 + Np]
            pb = fb[y0:y0 + Np, x0:x0 + Np]
            pa = pa - float(pa.mean())
            pb = pb - float(pb.mean())
            aw = pa * win
            bw = pb * win
            ea = float((aw * aw).sum())
            eb = float((bw * bw).sum())
            if ea < 1e-12 or eb < 1e-12:
                continue
            corr = np.fft.fftshift(
                np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real
            )
            corr = corr / (np.sqrt(ea * eb) + 1e-15)

            med = float(np.median(corr))
            mad = 1.4826 * float(np.median(np.abs(corr - med))) + 1e-9
            u, v, pk, ok = _corr_peak(corr, mid, R)
            if not ok:
                continue
            z = (pk - med) / mad
            if z <= 3.3:
                continue
            q = float(min(max(z - 3.3, 0.0), 10.0) ** 2)
            rows.append((ox, oy))
            us.append(u)
            vs.append(v)
            qs.append(q)

    if len(rows) < 8:
        return _fallback(A[48:80, 48:80], B[48:80, 48:80])

    xy = np.asarray(rows, dtype=float)
    uv = np.column_stack((np.asarray(us, dtype=float), np.asarray(vs, dtype=float)))
    qv = np.asarray(qs, dtype=float)

    xs = xy[:, 0] / 10.0
    ys = xy[:, 1] / 10.0
    Bm = np.column_stack((
        np.ones(len(xy)), xs, ys, xs * xs, xs * ys, ys * ys
    ))

    # Concentrate on the neighbourhood of the requested central block while
    # retaining enough area to determine local gradients and curvature.
    r2 = xy[:, 0] ** 2 + xy[:, 1] ** 2
    base = qv * np.exp(-r2 / (2.0 * 15.0 * 15.0)) + 1e-12

    W = base.copy()
    coefs = np.zeros((6, 2), dtype=float)
    for it in range(5):
        coefs[:, 0] = _solve_weighted(Bm, uv[:, 0], W, 2e-4)
        coefs[:, 1] = _solve_weighted(Bm, uv[:, 1], W, 2e-4)
        pred = Bm @ coefs
        res = np.sqrt((uv[:, 0] - pred[:, 0]) ** 2 +
                      (uv[:, 1] - pred[:, 1]) ** 2)
        sc = 1.4826 * float(np.median(res)) + 0.12
        rob = 1.0 / (1.0 + (res / (2.2 * sc)) ** 2)
        W = base * rob

    # A patch-correlation peak measures the particle-weighted mean over its
    # Hann window.  For a smooth quadratic field this adds c_xx*var_patch in
    # the constant term.  The requested 10x10 mean adds c_xx*8.25 instead.
    var_hann = 18.8  # pixels^2, 1-D variance of a 24-pixel Hann window
    corr_q = (var_hann - 8.25) / 100.0

    u0 = float(coefs[0, 0] - corr_q * (coefs[3, 0] + coefs[5, 0]))
    v0 = float(coefs[0, 1] - corr_q * (coefs[3, 1] + coefs[5, 1]))

    return float(np.clip(u0, -9.0, 9.0)), float(np.clip(v0, -9.0, 9.0))
