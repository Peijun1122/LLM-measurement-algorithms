import numpy as np
from scipy import ndimage as nd

CEN = 63.5
SC = 25.0


def _peak(S, R):
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)

    def sub(a, b, c):
        den = a - 2.0 * b + c
        if den < -1e-12:
            return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        return 0.0

    ox = sub(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < S.shape[1] - 1 else 0.0
    oy = sub(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < S.shape[0] - 1 else 0.0
    return i - R + ox, j - R + oy


def _prep(D):
    return nd.gaussian_filter(D, 0.8, mode="nearest") - nd.gaussian_filter(D, 2.7, mode="nearest")


def _init_shift(a, b):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n]
    w = np.exp(-((xx - CEN) ** 2 + (yy - CEN) ** 2) / (2.0 * 13.0 ** 2))
    sw = w.sum() + 1e-12
    x = (a - float((a * w).sum() / sw)) * w
    y = (b - float((b * w).sum() / sw)) * w
    if float((x * x).sum() + (y * y).sum()) < 1e-12:
        return 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(x)) * np.fft.fft2(y)).real)
    c = n // 2
    R = 10
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    u1, v1 = _peak(S, R)
    u2, v2 = _peak(S[::-1, ::-1], R)
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2)


def _detect(S):
    med = np.median(S)
    mad = 1.4826 * np.median(np.abs(S - med)) + 1e-9
    thr = max(3.4 * mad, 1e-7)
    mx = nd.maximum_filter(S, size=3, mode="nearest")
    m = (S == mx) & (S > thr)
    m[:2, :] = m[-2:, :] = False
    m[:, :2] = m[:, -2:] = False
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)
    amp = S[ys, xs]
    if ys.size > 450:
        take = np.argpartition(amp, -450)[-450:]
        ys, xs, amp = ys[take], xs[take], amp[take]
    bv = S[ys, xs]
    lv = S[ys, xs - 1]
    rv = S[ys, xs + 1]
    uv = S[ys - 1, xs]
    dv = S[ys + 1, xs]
    dxden = lv - 2.0 * bv + rv
    dyden = uv - 2.0 * bv + dv
    dx = np.where(dxden < -1e-12, 0.5 * (lv - rv) / np.where(dxden < -1e-12, dxden, -1.0), 0.0)
    dy = np.where(dyden < -1e-12, 0.5 * (uv - dv) / np.where(dyden < -1e-12, dyden, -1.0), 0.0)
    dx = np.clip(dx, -0.5, 0.5)
    dy = np.clip(dy, -0.5, 0.5)
    return np.stack((xs + dx, ys + dy), axis=1), amp


def _basis(P):
    x = (P[:, 0] - CEN) / SC
    y = (P[:, 1] - CEN) / SC
    return np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=1)


def _fit_pairs(PA, PB, C, gate, sw):
    if PA.shape[0] == 0 or PB.shape[0] == 0:
        return C, 0
    U = _basis(PA) @ C
    mid0 = PA + 0.5 * np.clip(U, -14.0, 14.0)
    U = _basis(mid0) @ C
    pred = PA + np.clip(U, -14.0, 14.0)

    d2 = ((pred[:, None, 0] - PB[None, :, 0]) ** 2 +
          (pred[:, None, 1] - PB[None, :, 1]) ** 2)
    jb = np.argmin(d2, axis=1)
    ib = np.argmin(d2, axis=0)
    rows = np.arange(PA.shape[0])
    dmin = d2[rows, jb]
    ii = np.nonzero((ib[jb] == rows) & (dmin < gate * gate))[0]
    if ii.size < 2:
        return C, int(ii.size)
    jj = jb[ii]
    obs = PB[jj] - PA[ii]
    mid = 0.5 * (PA[ii] + PB[jj])
    B = _basis(mid)

    dp = np.sqrt(dmin[ii])
    wg = np.exp(-(dp * dp) / (2.0 * (0.65 * gate) ** 2))
    r2 = (mid[:, 0] - CEN) ** 2 + (mid[:, 1] - CEN) ** 2
    ws = np.exp(-r2 / (2.0 * sw * sw))
    w0 = wg * ws + 1e-12

    spread = np.sqrt(np.var(mid[:, 0]) + np.var(mid[:, 1]))
    use2 = (ii.size >= 9 and spread > 7.0)
    rob = np.ones(ii.size)
    for _ in range(3):
        wt = w0 * rob
        H = B.T @ (B * wt[:, None])
        rhs = B.T @ (wt[:, None] * obs)
        tr = float(np.trace(H)) / 6.0 + 1e-9
        if use2:
            rd = np.array([1e-7, 1e-5, 1e-5, 3e-3, 3e-3, 3e-3]) * tr
        else:
            rd = np.array([1e-7, 1e-4, 1e-4, 50.0, 50.0, 50.0]) * tr
        H = H + np.diag(rd)
        try:
            Cn = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(Cn).all():
            break
        C = Cn
        res = obs - B @ C
        rm = np.sqrt((res * res).sum(axis=1))
        sc = max(1.4826 * float(np.median(rm)), 0.10)
        rob = 1.0 / (1.0 + (rm / (2.5 * sc)) ** 2)
    return C, int(ii.size)


def _track(PA, PB, u0, v0):
    if PA.shape[0] == 0 or PB.shape[0] == 0:
        return float(u0), float(v0)
    ra = np.hypot(PA[:, 0] - CEN, PA[:, 1] - CEN)
    rb = np.hypot(PB[:, 0] - CEN, PB[:, 1] - CEN)
    QA = PA[ra < 58.0]
    QB = PB[rb < 70.0]
    if QA.shape[0] == 0 or QB.shape[0] == 0:
        return float(u0), float(v0)

    C = np.zeros((6, 2), float)
    C[0, 0] = u0
    C[0, 1] = v0
    for gate, sw in ((6.0, 26.0), (4.5, 23.0), (3.5, 21.0), (2.8, 19.0)):
        C, cnt = _fit_pairs(QA, QB, C, gate, sw)
        if not np.isfinite(C).all():
            C = np.zeros((6, 2), float)
            C[0, 0], C[0, 1] = u0, v0
    av = 8.25 / (SC * SC)
    ans = C[0, :] + (C[3, :] + C[5, :]) * av
    if not np.isfinite(ans).all() or np.hypot(ans[0], ans[1]) > 16.0:
        return float(u0), float(v0)
    return float(ans[0]), float(ans[1])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    SA = _prep(A - G)
    SB = _prep(B - G)

    u0, v0 = _init_shift(SA, SB)
    PA, _ = _detect(SA)
    PB, _ = _detect(SB)

    u1, v1 = _track(PA, PB, u0, v0)
    u2, v2 = _track(PB, PA, -u0, -v0)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(u), float(v)
