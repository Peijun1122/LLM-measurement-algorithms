import numpy as np
from scipy import ndimage as nd

N = 128
CX = CY = 63.5
L = 24.0

_yy, _xx = np.mgrid[:N, :N].astype(float)
_X = (_xx - CX) / L
_Y = (_yy - CY) / L
_R2 = (_xx - CX) ** 2 + (_yy - CY) ** 2
_B6 = np.column_stack([
    np.ones(N * N), _X.ravel(), _Y.ravel(),
    (_X * _X).ravel(), (_X * _Y).ravel(), (_Y * _Y).ravel()
])


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    return d - nd.gaussian_filter(d, 5.0)


def _choose_scale(PA):
    S = nd.gaussian_filter(PA, 0.6)
    med = np.median(S)
    sig = 1.4826 * np.median(np.abs(S - med)) + 1e-9
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.where((S == mx) & (S > med + 2.8 * sig))
    keep = (xs >= 2) & (xs <= N - 3) & (ys >= 2) & (ys <= N - 3)
    ys, xs = ys[keep], xs[keep]
    if len(xs) == 0:
        return 32.0, 0.0
    r2 = (xs - CX) ** 2 + (ys - CY) ** 2
    for s in (11.0, 14.0, 18.0, 23.0, 29.0, 36.0, 44.0):
        ne = float(np.sum(np.exp(-r2 / (2.0 * s * s))))
        if ne >= 10.0:
            return s, ne
    ne = float(np.sum(np.exp(-r2 / (2.0 * 44.0 * 44.0))))
    return 44.0, ne


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _corr_peaks(PA, PB, s):
    si = float(np.clip(s, 11.0, 22.0))
    w = np.exp(-_R2 / (2.0 * si * si))
    a = PA * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(PB)).real
    )
    R = 9
    Z = C[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    mx = nd.maximum_filter(Z, size=3, mode='nearest')
    ys, xs = np.where(Z == mx)
    out = []
    if len(xs) > 0:
        vals = Z[ys, xs]
        order = np.argsort(vals)[::-1]
        for q in order:
            u = int(xs[q] - R)
            v = int(ys[q] - R)
            ok = True
            for u0, v0, _ in out:
                if max(abs(u - u0), abs(v - v0)) < 2.5:
                    ok = False
                    break
            if not ok:
                continue
            row = 64 + v
            col = 64 + u
            fu = _parab(C[row, col - 1], C[row, col], C[row, col + 1])
            fv = _parab(C[row - 1, col], C[row, col], C[row + 1, col])
            out.append((float(u + fu), float(v + fv), float(vals[q])))
            if len(out) >= 4:
                break
    if not out:
        out = [(0.0, 0.0, 0.0)]
    return out


def _iterate(a, b, pu, pv, k, w0f, iters):
    Bk = _B6[:, :k]
    pu = np.asarray(pu, float).copy()
    pv = np.asarray(pv, float).copy()
    NN = N * N
    for _ in range(iters):
        U = (Bk @ pu).reshape(N, N)
        V = (Bk @ pv).reshape(N, N)
        yy = _yy + V
        xx = _xx + U
        bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        r = bw - a
        valid = (yy >= 0.0) & (yy <= N - 1.0) & (xx >= 0.0) & (xx <= N - 1.0)
        vf = valid.ravel()
        rf = r.ravel()
        wbase = w0f * vf
        sw = float(wbase.sum())
        if sw <= 1e-10:
            break
        sc = np.sqrt(float(np.sum(wbase * rf * rf)) / sw) + 1e-9
        rob = 1.0 / (1.0 + (rf / (2.0 * sc)) ** 2)
        w = wbase * rob
        sqw = np.sqrt(w)

        gy, gx = np.gradient(bw)
        gxf = gx.ravel()
        gyf = gy.ravel()

        J = np.empty((NN, 2 * k), float)
        J[:, :k] = Bk * (gxf * sqw)[:, None]
        J[:, k:] = Bk * (gyf * sqw)[:, None]
        H = J.T @ J
        rhs = -J.T @ (rf * sqw)

        tr = max(float(np.trace(H)) / (2.0 * k), 1e-12)
        damp = np.ones(2 * k, float)
        damp[0] = damp[k] = 0.005
        if k >= 3:
            damp[1:3] = 0.03
            damp[k + 1:k + 3] = 0.03
        if k == 6:
            damp[3:6] = 0.12
            damp[k + 3:k + 6] = 0.12
        H = H + np.diag(damp * tr)
        try:
            dp = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            dp = np.linalg.lstsq(H, rhs, rcond=None)[0]

        du = dp[:k].copy()
        dv = dp[k:].copy()
        du[0] = np.clip(du[0], -1.0, 1.0)
        dv[0] = np.clip(dv[0], -1.0, 1.0)
        if k >= 3:
            du[1:3] = np.clip(du[1:3], -0.5, 0.5)
            dv[1:3] = np.clip(dv[1:3], -0.5, 0.5)
        if k == 6:
            du[3:6] = np.clip(du[3:6], -0.25, 0.25)
            dv[3:6] = np.clip(dv[3:6], -0.25, 0.25)
        pu += du
        pv += dv
    return pu, pv


def _score(a, b, pu, pv, k, wsf):
    Bk = _B6[:, :k]
    U = (Bk @ pu).reshape(N, N)
    V = (Bk @ pv).reshape(N, N)
    yy = _yy + V
    xx = _xx + U
    bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
    r = bw - a
    valid = (yy >= 0.0) & (yy <= N - 1.0) & (xx >= 0.0) & (xx <= N - 1.0)
    vf = valid.ravel()
    wb = wsf * vf
    sw = float(wb.sum())
    if sw <= 1e-10:
        return 1e30
    vals = np.abs(r.ravel()[vf]) if np.any(vf) else np.array([1.0])
    noise = 1.4826 * float(np.median(vals)) + 1e-9
    z = r.ravel() / (2.0 * noise)
    return float(np.sum(wb * np.log1p(z * z)) / sw)


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    s, neff = _choose_scale(PA)
    s = float(s)
    w0 = np.exp(-_R2 / (2.0 * s * s))
    w0[_R2 > (2.8 * s) ** 2] = 0.0
    w0f = w0.ravel()
    wsf = np.exp(-_R2 / (2.0 * 10.0 * 10.0)).ravel()

    cands = _corr_peaks(PA, PB, s)

    # Coarse evaluation of several correlation peaks.
    Ac = nd.gaussian_filter(PA, 1.5)
    Bc = nd.gaussian_filter(PB, 1.5)
    best = None
    best_sc = 1e30
    for u0, v0, _ in cands[:4]:
        pu = np.array([u0, 0.0, 0.0], float)
        pv = np.array([v0, 0.0, 0.0], float)
        pu, pv = _iterate(Ac, Bc, pu, pv, 3, w0f, 4)
        sc = _score(Ac, Bc, pu, pv, 3, wsf)
        if sc < best_sc:
            best_sc = sc
            best = (pu.copy(), pv.copy())

    if best is None:
        pu = np.array([0.0, 0.0, 0.0], float)
        pv = np.array([0.0, 0.0, 0.0], float)
    else:
        pu, pv = best

    # Fine levels.
    A1 = nd.gaussian_filter(PA, 1.0)
    B1 = nd.gaussian_filter(PB, 1.0)
    pu, pv = _iterate(A1, B1, pu, pv, 3, w0f, 4)

    k = 6 if neff >= 14.0 else 3
    if k == 6:
        pu = np.concatenate([pu, np.zeros(3)])
        pv = np.concatenate([pv, np.zeros(3)])

    A05 = nd.gaussian_filter(PA, 0.5)
    B05 = nd.gaussian_filter(PB, 0.5)
    pu, pv = _iterate(A05, B05, pu, pv, k, w0f, 4)
    pu, pv = _iterate(PA, PB, pu, pv, k, w0f, 6)

    if k == 6:
        q = 8.25 / (L * L)
        u = pu[0] + q * (pu[3] + pu[5])
        v = pv[0] + q * (pv[3] + pv[5])
    else:
        u = pu[0]
        v = pv[0]
    return float(u), float(v)
