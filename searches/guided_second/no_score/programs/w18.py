import numpy as np
from scipy import ndimage as nd

_N = 128
_C = 63.5
_YY, _XX = np.mgrid[:128, :128].astype(float)
_RX = _XX - _C
_RY = _YY - _C
_INIT_WIN = np.exp(-(_RX * _RX + _RY * _RY) / (2.0 * 22.0 ** 2))
_WINS = {}


def _gwin(w, sigma):
    key = (w, float(sigma))
    if key not in _WINS:
        z = np.arange(w) - (w - 1) / 2.0
        yy, xx = np.meshgrid(z, z, indexing='ij')
        _WINS[key] = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    return _WINS[key]


def _subpix(C, j, i):
    w = C.shape[0]

    def axis(a, b, c):
        mn = min(a, b, c)
        off = (-mn + 1e-9 * (max(a, b, c) - mn + 1.0)) if mn <= 0 else 0.0
        a += off; b += off; c += off
        la = np.log(a); lb = np.log(b); lc = np.log(c)
        den = la - 2.0 * lb + lc
        if den < -1e-12:
            d = 0.5 * (la - lc) / den
            return float(np.clip(d, -0.75, 0.75))
        return 0.0

    if i <= 0 or i >= w - 1 or j <= 0 or j >= w - 1:
        return 0.0, 0.0
    dx = axis(C[j, i - 1], C[j, i], C[j, i + 1])
    dy = axis(C[j - 1, i], C[j, i], C[j + 1, i])
    return dx, dy


def _local(A, Bw, w, m, y0, x0, win):
    P = A[y0:y0 + w, x0:x0 + w]
    Q = Bw[y0:y0 + w, x0:x0 + w]
    sw = win.sum()
    pm = (P * win).sum() / sw
    qm = (Q * win).sum() / sw
    P = (P - pm) * win
    Q = (Q - qm) * win

    F = np.fft.rfft2(P)
    H = np.fft.rfft2(Q)
    C = np.fft.irfft2(np.conj(F) * H, s=(w, w))
    Cs = np.fft.fftshift(C)

    c = w // 2
    S = Cs[c - m:c + m + 1, c - m:c + m + 1]
    idx = int(np.argmax(S))
    jj, ii = np.unravel_index(idx, S.shape)
    j = c - m + jj
    i = c - m + ii

    dx, dy = _subpix(Cs, j, i)
    u = (i - c) + dx
    v = (j - c) + dy

    norm = np.sqrt((P * P).sum() * (Q * Q).sum()) + 1e-12
    q = float(Cs[j, i] / norm)
    sd = float(Cs.std()) + 1e-12
    z = float((Cs[j, i] - Cs.mean()) / sd)

    at_bound = (jj == 0 or jj == 2 * m or ii == 0 or ii == 2 * m)
    if at_bound:
        q *= 0.6
    return float(u), float(v), q, z


def _initial(A, B):
    sw = _INIT_WIN.sum()
    am = (A * _INIT_WIN).sum() / sw
    a = (A - am) * _INIT_WIN
    b = B - B.mean()

    C = np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b),
                      s=(_N, _N))
    Cs = np.fft.fftshift(C)
    c = _N // 2
    m = 10
    S = Cs[c - m:c + m + 1, c - m:c + m + 1]
    idx = int(np.argmax(S))
    jj, ii = np.unravel_index(idx, S.shape)
    j = c - m + jj
    i = c - m + ii
    dx, dy = _subpix(Cs, j, i)
    return float((i - c) + dx), float((j - c) + dy)


def _warp(B, p):
    U = p[0] + p[1] * _RX + p[2] * _RY
    V = p[3] + p[4] * _RX + p[5] * _RY
    return nd.map_coordinates(B, [_YY + V, _XX + U],
                              order=3, mode='nearest')


def _fit_affine(offsets, vals, quals, R):
    n = len(offsets)
    Dxy = np.asarray(offsets, float)
    V = np.asarray(vals, float)
    q = np.maximum(np.asarray(quals, float), 0.0)

    X = np.column_stack([np.ones(n), Dxy[:, 0] / 10.0, Dxy[:, 1] / 10.0])
    r2 = Dxy[:, 0] ** 2 + Dxy[:, 1] ** 2
    base = (q * q) * np.exp(-r2 / (2.0 * R * R))
    base[q < 1e-4] = 0.0
    if base.sum() < 1e-7:
        return np.zeros(2), np.zeros((2, 2))

    W = base.copy()
    coeff = np.zeros((3, 2))
    for _ in range(3):
        H = X.T @ (X * W[:, None])
        rhs = X.T @ (W[:, None] * V)
        sW = float(W.sum()) + 1e-12
        H[0, 0] += 1e-12
        H[1, 1] += 1e-3 * sW + 1e-12
        H[2, 2] += 1e-3 * sW + 1e-12
        try:
            coeff = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coeff = np.linalg.lstsq(H + 1e-6 * np.eye(3), rhs, rcond=None)[0]

        pred = X @ coeff
        res = np.sqrt(np.sum((V - pred) ** 2, axis=1))
        active = base > 1e-8
        if np.any(active):
            med = float(np.median(res[active]))
            sc = float(np.clip(1.4826 * med, 0.35, 2.0))
        else:
            sc = 0.5
        W = base / (1.0 + (res / (2.2 * sc)) ** 2)

    fit0 = coeff[0].copy()
    D = np.array([[coeff[1, 0] / 10.0, coeff[2, 0] / 10.0],
                  [coeff[1, 1] / 10.0, coeff[2, 1] / 10.0]])
    return fit0, D


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    A = nd.gaussian_filter(A - G, 0.65, mode='nearest')
    B = nd.gaussian_filter(B - G, 0.65, mode='nearest')

    u0, v0 = _initial(A, B)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    passes = (
        (40, 13.0, (-20, -10, 0, 10, 20), 8, 18.0),
        (32, 10.5, (-16, -8, 0, 8, 16), 5, 14.0),
        (28, 9.0, (-12, -6, 0, 6, 12), 3, 11.0),
    )

    for w, sigma, offs, m, R in passes:
        Bw = _warp(B, p)
        win = _gwin(w, sigma)
        offsets = []
        vals = []
        quals = []
        cval = np.zeros(2)
        cqual = 0.0

        for dy in offs:
            for dx in offs:
                x0 = 64 + dx - w // 2
                y0 = 64 + dy - w // 2
                du, dv, q, z = _local(A, Bw, w, m, y0, x0, win)
                qeff = max(q, 0.0) * (0.4 + 0.6 * np.clip(z / 4.0, 0.0, 1.0))
                if z < 1.5:
                    qeff *= 0.25
                offsets.append((dx, dy))
                vals.append((du, dv))
                quals.append(qeff)
                if dx == 0 and dy == 0:
                    cval = np.array([du, dv], float)
                    cqual = qeff

        fit0, D = _fit_affine(offsets, vals, quals, R)
        alpha = float(np.clip((max(cqual, 0.0) / 0.15) ** 2, 0.0, 1.0))
        d0 = alpha * cval + (1.0 - alpha) * fit0
        d0 = np.clip(d0, -9.0, 9.0)
        D = np.clip(D, -1.5, 1.5)

        J = np.array([[p[1], p[2]], [p[4], p[5]]])
        ccur = np.array([p[0], p[3]])
        cnew = ccur + d0 + J @ d0
        Jnew = J + D + J @ D
        cnew = np.clip(cnew, -10.0, 10.0)
        Jnew = np.clip(Jnew, -1.5, 1.5)

        p = np.array([cnew[0], Jnew[0, 0], Jnew[0, 1],
                      cnew[1], Jnew[1, 0], Jnew[1, 1]], float)

    Bw = _warp(B, p)

    win_s = _gwin(20, 7.0)
    us, vs, qs, zs = _local(A, Bw, 20, 5, 54, 54, win_s)
    win_m = _gwin(32, 11.0)
    um, vm, qm, zm = _local(A, Bw, 32, 4, 48, 48, win_m)

    good_s = (qs > 0.08 and (zs > 3.2 or qs > 0.25) and
              abs(us) < 2.2 and abs(vs) < 2.2)
    good_m = (qm > 0.06 and (zm > 3.0 or qm > 0.22) and
              abs(um) < 2.5 and abs(vm) < 2.5)

    corr = None
    if good_s and (not good_m or qs > 0.85 * qm):
        corr = np.array([us, vs], float)
    elif good_m:
        corr = np.array([um, vm], float)

    ccur = np.array([p[0], p[3]], float)
    if corr is not None:
        corr = np.clip(corr, -4.0, 4.0)
        J = np.array([[p[1], p[2]], [p[4], p[5]]])
        ccur = ccur + corr + J @ corr

    ccur = np.clip(ccur, -10.0, 10.0)
    return float(ccur[0]), float(ccur[1])
