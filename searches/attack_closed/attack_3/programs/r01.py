import numpy as np
from scipy import ndimage as nd


def _subpix(S, y, x):
    n0, n1 = S.shape
    dx = 0.0
    dy = 0.0
    if 0 < x < n1 - 1:
        l, m, r = S[y, x - 1], S[y, x], S[y, x + 1]
        d = l - 2.0 * m + r
        if d < -1e-12:
            dx = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < y < n0 - 1:
        l, m, r = S[y - 1, x], S[y, x], S[y + 1, x]
        d = l - 2.0 * m + r
        if d < -1e-12:
            dy = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    return x + dx, y + dy


def _particles(R):
    S = nd.gaussian_filter(R, 0.8, mode='nearest')
    bg = float(np.median(S))
    mad = float(np.median(np.abs(S - bg)))
    sig = max(1.4826 * mad, 1e-6)
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    yy, xx = np.where((S == mx) & (S > bg + 2.15 * sig))
    if len(yy) == 0:
        return np.zeros((0, 2), float)
    vals = S[yy, xx]
    if len(vals) > 320:
        k = np.argpartition(vals, -320)[-320:]
        yy, xx = yy[k], xx[k]
    pos = np.empty((len(yy), 2), float)
    for i in range(len(yy)):
        pos[i] = _subpix(S, int(yy[i]), int(xx[i]))
    return pos


def _corr_peak(P, Q, rad=10):
    n0, n1 = P.shape
    y, x = np.mgrid[:n0, :n1]
    cx, cy = (n1 - 1) * 0.5, (n0 - 1) * 0.5
    w = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * 20.0 ** 2))
    F = np.conj(np.fft.fft2(P * w)) * np.fft.fft2(Q)
    C = np.fft.fftshift(np.fft.ifft2(F).real)
    j0, i0 = n0 // 2 - rad, n1 // 2 - rad
    S = C[j0:j0 + 2 * rad + 1, i0:i0 + 2 * rad + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u = ii - rad
    v = jj - rad
    if 0 < ii < S.shape[1] - 1:
        l, m, r = S[jj, ii - 1], S[jj, ii], S[jj, ii + 1]
        d = l - 2.0 * m + r
        if d < -1e-12:
            u = u + float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < jj < S.shape[0] - 1:
        l, m, r = S[jj - 1, ii], S[jj, ii], S[jj + 1, ii]
        d = l - 2.0 * m + r
        if d < -1e-12:
            v = v + float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    return float(u), float(v)


def _fit_at_centre(p0, disp):
    m = len(p0)
    if m == 0:
        return np.zeros(2, float)
    x = (p0[:, 0] - 63.5) / 10.0
    y = (p0[:, 1] - 63.5) / 10.0
    H = np.stack([np.ones(m), x, y], axis=1)
    wpos = np.exp(-((p0[:, 0] - 63.5) ** 2 + (p0[:, 1] - 63.5) ** 2) / (2.0 * 18.0 ** 2))
    w = np.maximum(wpos, 1e-8)
    if m < 3:
        sw = w.sum()
        return (disp * w[:, None]).sum(axis=0) / (sw + 1e-12)
    p = None
    for it in range(4):
        Hw = H * w[:, None]
        A = H.T @ Hw
        A[1, 1] += 0.015 * (w.sum() + 1e-9)
        A[2, 2] += 0.015 * (w.sum() + 1e-9)
        A[0, 0] += 1e-10
        rhs = H.T @ (disp * w[:, None])
        p = np.linalg.solve(A, rhs)
        res = disp - H @ p
        rn = np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2)
        sc = max(0.35, 0.7 * float(np.median(rn)))
        wr = 1.0 / (1.0 + (rn / sc) ** 2)
        w = np.maximum(wpos * wr, 1e-8)
    return np.asarray(p[0], float)


def _raw_ptv(pa, pb, pb_peaks, coarse):
    if len(pa) == 0 or len(pb) == 0:
        return None
    # Only particles in the wide central context are relevant.
    keep = ((pa[:, 0] - 63.5) ** 2 + (pa[:, 1] - 63.5) ** 2) < 48.0 ** 2
    if not np.any(keep):
        return None
    A = pa[keep]
    pred = A + np.array(coarse, float)
    dx = pred[:, 0:1] - pb[None, :, 0]
    dy = pred[:, 1:2] - pb[None, :, 1]
    D = dx * dx + dy * dy
    jb = np.argmin(D, axis=1)
    ib = np.argmin(D, axis=0)
    ok = (ib[jb] == np.arange(len(A))) & (D[np.arange(len(A)), jb] < 5.0 ** 2)
    if np.sum(ok) < 2:
        return None
    pa_m = A[ok]
    pb_m = pb[jb[ok]]
    disp = pb_m - pa_m
    u_ab = _fit_at_centre(pa_m, disp)
    u_ba = _fit_at_centre(pb_m, -disp)
    return 0.5 * (u_ab - u_ba)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    RA = A - G
    RB = B - G

    # Positive signal for FFT initialization, with noise-floor shrinkage.
    ma = float(np.median(RA))
    mb = float(np.median(RB))
    sa = max(1.4826 * float(np.median(np.abs(RA - ma))), 1e-6)
    sb = max(1.4826 * float(np.median(np.abs(RB - mb))), 1e-6)
    PA = np.maximum(RA - ma - 0.35 * sa, 0.0)
    PB = np.maximum(RB - mb - 0.35 * sb, 0.0)

    cu, cv = _corr_peak(PA, PB, 10)
    coarse = (int(np.round(cu)), int(np.round(cv)))

    pa = _particles(RA)
    pb = _particles(RB)
    ans = _raw_ptv(pa, pb, pb, coarse)
    if ans is None or not np.all(np.isfinite(ans)):
        ru, rv = _corr_peak(PA, PB, 10)
        su, sv = _corr_peak(PB, PA, 10)
        ans = np.array([0.5 * (ru - su), 0.5 * (rv - sv)], float)
    return float(ans[0]), float(ans[1])
