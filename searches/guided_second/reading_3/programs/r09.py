import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= np.median(D)
    D -= nd.gaussian_filter(D, 5.0, mode="reflect")
    D -= np.median(D)
    s = 1.4826 * np.median(np.abs(D)) + 1e-6
    D /= s
    return np.clip(D, -8.0, 8.0)


def _sub(l, m, r):
    d = l - 2.0 * m + r
    if d < -1e-10:
        return float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))
    if l > 1e-9 and m > 1e-9 and r > 1e-9:
        dl = np.log(l) - 2.0 * np.log(m) + np.log(r)
        if dl < -1e-10:
            return float(np.clip(0.5 * (np.log(l) - np.log(r)) / dl,
                                 -0.6, 0.6))
    return 0.0


def _peak(C, R):
    n = C.shape[0]
    cn = n // 2
    S = C[cn - R - 1:cn + R + 2, cn - R - 1:cn + R + 2]
    T = S[1:-1, 1:-1]
    jj, ii = np.unravel_index(np.argmax(T), T.shape)
    j, i = jj + 1, ii + 1
    c0 = float(S[j, i])
    if c0 <= 0.0:
        return None
    dx = _sub(float(S[j, i - 1]), c0, float(S[j, i + 1]))
    dy = _sub(float(S[j - 1, i]), c0, float(S[j + 1, i]))
    return (i - (R + 1) + dx, j - (R + 1) + dy)


def _corr_init(P, Q):
    n = P.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 18.0 * 18.0))
    a = P * w
    b = Q * w
    fp = np.fft.fft2(a)
    fq = np.fft.fft2(b)
    C1 = np.fft.fftshift(np.fft.ifft2(np.conj(fp) * fq).real)
    C2 = np.fft.fftshift(np.fft.ifft2(np.conj(fq) * fp).real)
    p1 = _peak(C1, 11)
    p2 = _peak(C2, 11)
    if p1 is None or p2 is None:
        return 0.0, 0.0
    u = 0.5 * (p1[0] - p2[0])
    v = 0.5 * (p1[1] - p2[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))


def _detect(P):
    S = nd.gaussian_filter(P, 0.65, mode="reflect")
    mx = nd.maximum_filter(S, size=3, mode="nearest")
    jj, ii = np.nonzero((S == mx) & (S > 1.55))
    if len(ii) == 0:
        return np.zeros((0, 3), float)
    vals = S[jj, ii]
    order = np.argsort(vals)[::-1][:320]
    jj = jj[order]
    ii = ii[order]
    out = []
    n = S.shape[0]
    for j, i, amp in zip(jj, ii, S[jj, ii]):
        if j < 1 or j >= n - 1 or i < 1 or i >= n - 1:
            continue
        den = nd.sobel(S[j - 1:j + 2, i - 1:i + 2], axis=0) if False else None
        c = float(S[j, i])
        l = float(S[j, i - 1]); r = float(S[j, i + 1])
        u = float(S[j - 1, i]); d = float(S[j + 1, i])
        hxx = l + r - 2.0 * c
        hyy = u + d - 2.0 * c
        gx = 0.5 * (r - l)
        gy = 0.5 * (d - u)
        hxy = 0.25 * (float(S[j + 1, i + 1]) + float(S[j - 1, i - 1])
                      - float(S[j + 1, i - 1]) - float(S[j - 1, i + 1]))
        det = hxx * hyy - hxy * hxy
        dx = _sub(l, c, r)
        dy = _sub(u, c, d)
        if hxx < -1e-8 and hyy < -1e-8 and det > 1e-10:
            qx = -(hyy * gx - hxy * gy) / det
            qy = (hxy * gx - hxx * gy) / det
            if abs(qx) < 0.9 and abs(qy) < 0.9:
                dx, dy = qx, qy
        out.append((i + float(np.clip(dx, -0.75, 0.75)),
                    j + float(np.clip(dy, -0.75, 0.75)),
                    float(amp)))
    if len(out) == 0:
        return np.zeros((0, 3), float)
    return np.asarray(out, float)


def _basis_global(x, y):
    xn = (x - 63.5) / 40.0
    yn = (y - 63.5) / 40.0
    return np.stack([np.ones_like(xn), xn, yn,
                     xn * xn, xn * yn, yn * yn], axis=1)


def _fit_global(x, y, du, dv, w0):
    N = len(x)
    if N < 5:
        return None
    B = _basis_global(x, y)
    w = np.asarray(w0, float).copy()
    sw = float(w.sum()) + 1e-12
    reg = sw * np.array([1e-8, 2e-4, 2e-4, 6e-3, 6e-3, 6e-3])
    coef = None
    for it in range(5):
        H = B.T @ (B * w[:, None])
        H += np.diag(reg)
        rhs = B.T @ (w[:, None] * np.stack([du, dv], axis=1))
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(coef)):
            return None
        pred = B @ coef
        rad = np.hypot(du - pred[:, 0], dv - pred[:, 1])
        med = float(np.median(rad)) + 1e-6
        cc = max(0.45, 1.8 * med)
        wr = 1.0 / (1.0 + (rad / cc) ** 2)
        w = np.asarray(w0, float) * wr
    return coef


def _predict_global(coef, x, y):
    if coef is None:
        return np.zeros_like(x), np.zeros_like(y)
    B = _basis_global(x, y)
    d = B @ coef
    return d[:, 0], d[:, 1]


def _match(Apts, Bpts, pdu, pdv, R):
    if len(Apts) == 0 or len(Bpts) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    px = Apts[:, 0] + pdu
    py = Apts[:, 1] + pdv
    bx = Bpts[:, 0][None, :]
    by = Bpts[:, 1][None, :]
    dx = px[:, None] - bx
    dy = py[:, None] - by
    D2 = dx * dx + dy * dy
    ja = np.argmin(D2, axis=1)
    dmin = D2[np.arange(len(Apts)), ja]
    jb = np.argmin(D2, axis=0)
    ia_keep = []
    jb_keep = []
    R2 = R * R
    for i in range(len(Apts)):
        j = int(ja[i])
        if dmin[i] < R2 and int(jb[j]) == i:
            ia_keep.append(i)
            jb_keep.append(j)
    return np.asarray(ia_keep, int), np.asarray(jb_keep, int)


def _basis_local(dx, dy, h):
    zx = dx / h
    zy = dy / h
    return np.stack([np.ones_like(zx), zx, zy,
                     0.5 * zx * zx, zx * zy, 0.5 * zy * zy], axis=1)


def _local_fit(x, y, du, dv, h):
    N = len(x)
    if N < 4:
        if N == 0:
            return None
        w = np.exp(-((x - 63.5) ** 2 + (y - 63.5) ** 2) / (2.0 * h * h))
        sw = float(w.sum()) + 1e-12
        return float((w * du).sum() / sw), float((w * dv).sum() / sw)
    dx = x - 63.5
    dy = y - 63.5
    B = _basis_local(dx, dy, h)
    w0 = np.exp(-(dx * dx + dy * dy) / (2.0 * h * h))
    w = w0.copy()
    sw = float(w.sum()) + 1e-12
    coef = None
    for _ in range(6):
        H = B.T @ (B * w[:, None])
        reg = sw * np.array([1e-9, 4e-4, 4e-4, 0.035, 0.045, 0.035])
        H += np.diag(reg)
        rhs = B.T @ (w[:, None] * np.stack([du, dv], axis=1))
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coef = None
            break
        if not np.all(np.isfinite(coef)):
            coef = None
            break
        pred = B @ coef
        rad = np.hypot(du - pred[:, 0], dv - pred[:, 1])
        med = float(np.median(rad)) + 1e-6
        cc = float(np.clip(2.2 * med, 0.18, 1.2))
        wr = 1.0 / (1.0 + (rad / cc) ** 2)
        w = w0 * wr
    if coef is None:
        sw = float(w0.sum()) + 1e-12
        return float((w0 * du).sum() / sw), float((w0 * dv).sum() / sw)
    off = np.arange(-4.5, 5.0, 1.0)
    ox, oy = np.meshgrid(off, off)
    Bc = _basis_local(ox.ravel(), oy.ravel(), h).mean(axis=0)
    return float(Bc @ coef[:, 0]), float(Bc @ coef[:, 1])


def _direction(Apts, Bpts, u0, v0, h):
    ca = np.array([63.5, 63.5])
    ra = np.hypot(Apts[:, 0] - ca[0], Apts[:, 1] - ca[1])
    rb = np.hypot(Bpts[:, 0] - ca[0], Bpts[:, 1] - ca[1])
    A = Apts[ra < 48.0]
    B = Bpts[rb < 48.0]
    if len(A) < 3 or len(B) < 3:
        return float(u0), float(v0)

    coef = np.zeros((6, 2), float)
    coef[0, 0] = u0
    coef[0, 1] = v0
    last = (np.zeros(0, int), np.zeros(0, int))
    lastA = A
    lastB = B

    for R in (5.5, 4.0, 2.8, 2.0, 1.5):
        pdu, pdv = _predict_global(coef, A[:, 0], A[:, 1])
        ia, jb = _match(A, B, pdu, pdv, R)
        if len(ia) < 4:
            continue
        xa = A[ia, 0]; ya = A[ia, 1]
        du = B[jb, 0] - xa
        dv = B[jb, 1] - ya
        w0 = np.exp(-((xa - 63.5) ** 2 + (ya - 63.5) ** 2) /
                    (2.0 * 27.0 * 27.0))
        amp = 0.5 * (A[ia, 2] + B[jb, 2])
        w0 *= np.sqrt(np.clip(amp, 0.5, 8.0))
        cf = _fit_global(xa, ya, du, dv, w0)
        if cf is not None:
            coef = cf
        last = (ia, jb)
        lastA = A
        lastB = B

    ia, jb = last
    if len(ia) >= 3:
        xp = lastA[ia, 0]; yp = lastA[ia, 1]
        du = lastB[jb, 0] - xp
        dv = lastB[jb, 1] - yp
        amp = 0.5 * (lastA[ia, 2] + lastB[jb, 2])
        w_amp = np.sqrt(np.clip(amp, 0.5, 8.0))
        # Reject gross mismatches against the global prediction before local fit.
        pu, pv = _predict_global(coef, xp, yp)
        res = np.hypot(du - pu, dv - pv)
        keep = res < 2.2
        if np.sum(keep) >= 4:
            xp, yp, du, dv = xp[keep], yp[keep], du[keep], dv[keep]
            w_amp = w_amp[keep]
        out = _local_fit(xp, yp, du, dv, h)
        if out is not None:
            return out

    # Fallback: global quadratic prediction at the centre.
    xc = np.array([63.5])
    yc = np.array([63.5])
    gu, gv = _predict_global(coef, xc, yc)
    return float(gu[0]), float(gv[0])


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)
    dA = _detect(PA)
    dB = _detect(PB)

    cnt = 0.5 * (len(dA) + len(dB))
    dens = 100.0 * cnt / float(PA.size)
    h = float(np.clip(26.0 * (2.0 / max(dens, 0.5)) ** 0.25, 14.0, 30.0))

    u0, v0 = _corr_init(PA, PB)
    f1u, f1v = _direction(dA, dB, u0, v0, h)
    f2u, f2v = _direction(dB, dA, -u0, -v0, h)

    u = 0.5 * (f1u - f2u)
    v = 0.5 * (f1v - f2v)
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))
