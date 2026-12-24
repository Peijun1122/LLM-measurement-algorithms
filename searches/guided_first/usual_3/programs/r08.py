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
    alpha = 1.0 if gg < 1e-8 else float(np.clip((g * x).sum() / (gg + 1e-12), 0.2, 3.0))
    beta = 0.0

    for _ in range(3):
        r = x - alpha * g - beta
        mad = float(np.median(np.abs(r - np.median(r))))
        sig = 1.4826 * mad + 1e-6
        s = 2.2 * sig
        w = 1.0 / (1.0 + (r / s) ** 2)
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
            alpha = float(np.clip((sw * sgx - sg * sx) / det, 0.2, 3.0))
            beta = float((sg2 * sx - sg * sgx) / det)

    return X - (xm + alpha * (G - gm) + beta)


def _parabolic(l, m, r):
    den = l - 2.0 * m + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.75, 0.75))
    return 0.0


def _global_phase(a, b):
    n = a.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    sig = 11.0
    w = np.exp(-(((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sig * sig)))
    fa = np.fft.rfft2(a * w)
    fb = np.fft.rfft2(b * w)
    P = np.conj(fa) * fb
    mag = np.abs(P)
    eps = 1e-3 * (float(np.median(mag)) + 1e-12)
    F = P / ((mag + eps) ** 0.55)

    fx = np.fft.rfftfreq(n)[None, :]
    fy = np.fft.fftfreq(n)[:, None]
    fr = np.sqrt(fx * fx + fy * fy)
    H = np.exp(-((fr / 0.42) ** 4)) * (1.0 - np.exp(-((fr / 0.018) ** 2)))
    H[0, 0] = 0.0
    C = np.fft.fftshift(np.fft.irfft2(F * H, s=(n, n)))

    c0 = n // 2
    R = 11
    sub = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j = c0 - R + jj
    i = c0 - R + ii
    du = (i - c0) + _parabolic(C[j, i - 1], C[j, i], C[j, i + 1])
    dv = (j - c0) + _parabolic(C[j - 1, i], C[j, i], C[j + 1, i])
    if not (np.isfinite(du) and np.isfinite(dv)):
        du = dv = 0.0
    return float(np.clip(du, -10.5, 10.5)), float(np.clip(dv, -10.5, 10.5))


def _design(pos):
    x = pos[:, 0] / 10.0
    y = pos[:, 1] / 10.0
    return np.column_stack([np.ones(len(pos)), x, y, x * x, x * y, y * y])


def _fit_field(pos, vec, qual, spatial_sigma):
    if len(pos) < 6:
        return None
    pos = np.asarray(pos, float)
    vec = np.asarray(vec, float)
    qual = np.maximum(np.asarray(qual, float), 1e-6)
    r2 = (pos[:, 0] ** 2 + pos[:, 1] ** 2)
    base = qual * np.exp(-r2 / (2.0 * spatial_sigma * spatial_sigma))
    base = np.clip(base, 1e-6, 20.0)
    D = _design(pos)
    sw0 = max(float(base.sum()), 1e-6)
    pen = np.array([0.0, 0.02, 0.02, 0.25, 0.25, 0.25]) * sw0

    W = base.copy()
    P = np.zeros((6, 2), float)
    for _ in range(4):
        H = D.T @ (D * W[:, None])
        H = H + np.diag(pen)
        rhs = D.T @ (vec * W[:, None])
        try:
            P = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            P = np.linalg.lstsq(H, rhs, rcond=None)[0]
        pred = D @ P
        res = np.sqrt(((vec - pred) ** 2).sum(axis=1))
        W = base / (1.0 + (res / 0.8) ** 2)

    pred = D @ P
    res = np.sqrt(((vec - pred) ** 2).sum(axis=1))
    W = base / (1.0 + (res / 0.8) ** 2)
    rms = float(np.sqrt((W * res * res).sum() / (W.sum() + 1e-12)))
    return P, rms, len(pos)


def _local_pass(a, b, Xg, Yg, offsets, pred, sigma, R):
    n = a.shape[0]
    c = (n - 1) / 2.0
    c0 = n // 2
    FB = np.fft.rfft2(b)
    EB = nd.gaussian_filter(b * b, sigma, mode='nearest')

    positions = []
    vectors = []
    weights = []
    inv2s2 = 1.0 / (2.0 * sigma * sigma)

    for k, (ox, oy) in enumerate(offsets):
        gx = c + ox
        gy = c + oy
        dx = Xg - gx
        dy = Yg - gy
        w = np.exp(-(dx * dx + dy * dy) * inv2s2)
        wa = w * a
        sa2 = float(np.sum(wa * a))
        sw = float(w.sum())
        if sa2 < 1e-12 or sw < 1e-9:
            continue

        C = np.fft.fftshift(
            np.fft.irfft2(np.conj(np.fft.rfft2(wa)) * FB, s=(n, n))
        )

        if pred is None:
            lo_u, hi_u = -10, 10
            lo_v, hi_v = -10, 10
        else:
            pu = int(round(float(pred[k, 0])))
            pv = int(round(float(pred[k, 1])))
            lo_u = max(-11, pu - R)
            hi_u = min(11, pu + R)
            lo_v = max(-11, pv - R)
            hi_v = min(11, pv + R)
        if lo_u > hi_u or lo_v > hi_v:
            continue

        us = np.arange(lo_u, hi_u + 1)
        vs = np.arange(lo_v, hi_v + 1)
        ci = c0 + us
        cj = c0 + vs
        Cbox = C[np.ix_(cj, ci)]

        ey = np.clip(np.rint(gy + vs).astype(int), 0, n - 1)
        ex = np.clip(np.rint(gx + us).astype(int), 0, n - 1)
        Ebox = EB[np.ix_(ey, ex)]

        emax = float(np.percentile(Ebox, 90))
        floor = 0.03 * max(emax, 1e-12) + 1e-12
        S = Cbox / np.sqrt(np.maximum(Ebox, 0.0) + floor)
        jj, ii = np.unravel_index(np.argmax(S), S.shape)
        peak = float(S[jj, ii])
        Cpeak = float(Cbox[jj, ii])
        Epeak = max(float(Ebox[jj, ii]), 0.0)

        corr = Cpeak / np.sqrt(max(sa2, 1e-12) * Epeak * sw + 1e-30)
        if not np.isfinite(corr) or corr < 0.06:
            continue

        sx = _parabolic(S[jj, ii - 1], peak, S[jj, ii + 1]) if 0 < ii < len(us) - 1 else 0.0
        sy = _parabolic(S[jj - 1, ii], peak, S[jj + 1, ii]) if 0 < jj < len(vs) - 1 else 0.0

        mask = np.ones(S.shape, bool)
        y0, y1 = max(0, jj - 2), min(S.shape[0], jj + 3)
        x0, x1 = max(0, ii - 2), min(S.shape[1], ii + 3)
        mask[y0:y1, x0:x1] = False
        med = float(np.median(S))
        sd = float(np.std(S)) + 1e-9
        second = float(S[mask].max()) if np.any(mask) else med
        q = (peak - max(second, med)) / sd
        if jj == 0 or jj == S.shape[0] - 1 or ii == 0 or ii == S.shape[1] - 1:
            q *= 0.1
        if not np.isfinite(q) or q < 0.35:
            continue

        du = float(us[ii]) + sx
        dv = float(vs[jj]) + sy
        if abs(du) > 11.0 or abs(dv) > 11.0:
            continue

        wgt = max(corr, 0.0) * min(max(q, 0.0), 10.0)
        positions.append((ox, oy))
        vectors.append((du, dv))
        weights.append(wgt)

    if not positions:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    return np.asarray(positions, float), np.asarray(vectors, float), np.asarray(weights, float)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    a = _remove_background(A, G)
    b = _remove_background(B, G)
    a -= np.median(a)
    b -= np.median(b)
    a = a - nd.gaussian_filter(a, 8.0)
    b = b - nd.gaussian_filter(b, 8.0)
    a = nd.gaussian_filter(a, 0.55)
    b = nd.gaussian_filter(b, 0.55)

    ug, vg = _global_phase(a, b)

    Yg, Xg = np.mgrid[:n, :n].astype(float)
    off1 = np.array([[x, y] for y in (-16, -8, 0, 8, 16)
                     for x in (-16, -8, 0, 8, 16)], float)
    off2 = np.array([[x, y] for y in (-12, -6, 0, 6, 12)
                     for x in (-12, -6, 0, 6, 12)], float)

    p1, v1, q1 = _local_pass(a, b, Xg, Yg, off1, None, 7.5, 10)
    fit1 = _fit_field(p1, v1, q1, 22.0) if len(p1) >= 6 else None

    if fit1 is not None:
        D2 = _design(off2)
        pred2 = D2 @ fit1[0]
        pred2 = np.clip(pred2, -10.0, 10.0)
    else:
        pred2 = np.tile(np.array([ug, vg], float), (len(off2), 1))

    p2, v2, q2 = _local_pass(a, b, Xg, Yg, off2, pred2, 5.5, 3)
    fit2 = _fit_field(p2, v2, q2, 18.0) if len(p2) >= 6 else None

    chosen = None
    sig_used = 1.0
    if fit2 is not None and len(p2) >= 8 and fit2[1] < 1.25:
        chosen = fit2
        sig_used = 5.5
    elif fit1 is not None and len(p1) >= 6 and fit1[1] < 1.60:
        chosen = fit1
        sig_used = 7.5

    if chosen is None:
        u, v = ug, vg
    else:
        P = chosen[0]
        # A Gaussian-kernel estimate smooths a quadratic field by sigma^2;
        # correct it to the variance of the requested central 10 x 10 mean.
        curv = P[3, :] + P[5, :]
        centre = P[0, :] + ((8.25 - sig_used * sig_used) / 100.0) * curv
        u, v = float(centre[0]), float(centre[1])
        if not (np.isfinite(u) and np.isfinite(v)):
            u, v = ug, vg

    return float(np.clip(u, -11.5, 11.5)), float(np.clip(v, -11.5, 11.5))
