import numpy as np
from scipy import ndimage as nd

_CX = 63.5
_SC = 16.0
_NFFT = 48
_R = 10
_SH = np.arange(-_R, _R + 1)
_IDX = _SH % _NFFT

_Y, _X = np.mgrid[:128, :128].astype(np.float64)
_XN = (_X - _CX) / _SC
_YN = (_Y - _CX) / _SC
_X2 = _XN * _XN
_Y2 = _YN * _YN
_XY = _XN * _YN

_ax = np.array([-1.0, 0.0, 1.0])
_gx, _gy = np.meshgrid(_ax, _ax)
_D3 = np.column_stack([
    np.ones(9), _gx.ravel(), _gy.ravel(),
    (_gx * _gx).ravel(), (_gy * _gy).ravel(), (_gx * _gy).ravel()
])
_PINV3 = np.linalg.pinv(_D3)


def _peak1(l, c, r):
    if l > 0.0 and c > 0.0 and r > 0.0:
        ll = np.log(l); lc = np.log(c); lr = np.log(r)
        den = ll - 2.0 * lc + lr
        if den < -1e-11:
            d = 0.5 * (ll - lr) / den
            if abs(d) < 0.85:
                return float(np.clip(d, -0.8, 0.8))
    den = l - 2.0 * c + r
    if abs(den) > 1e-12:
        d = 0.5 * (l - r) / den
        if abs(d) < 0.85:
            return float(np.clip(d, -0.8, 0.8))
    return 0.0


def _subpix(S, y, x, n):
    ys = ((y - 1) % n, y % n, (y + 1) % n)
    xs = ((x - 1) % n, x % n, (x + 1) % n)
    T = S[np.ix_(ys, xs)]
    c0 = T[1, 1]
    if c0 <= 0.0:
        return 0.0, 0.0
    if np.all(T > 1e-11):
        beta = _PINV3 @ np.log(T).ravel()
        A = 2.0 * beta[3]
        B = beta[5]
        C = 2.0 * beta[4]
        det = A * C - B * B
        if A < 0.0 and C < 0.0 and det > 1e-11:
            rx = -beta[1]; ry = -beta[2]
            dx = (rx * C - B * ry) / det
            dy = (A * ry - B * rx) / det
            if abs(dx) < 0.85 and abs(dy) < 0.85:
                return float(np.clip(dx, -0.8, 0.8)), float(np.clip(dy, -0.8, 0.8))
    dx = _peak1(T[1, 0], T[1, 1], T[1, 2])
    dy = _peak1(T[0, 1], T[1, 1], T[2, 1])
    return dx, dy


def _prep(I, G):
    z = I.astype(np.float64) - G.astype(np.float64)
    z = z - nd.gaussian_filter(z, 6.0, mode='reflect')
    z = nd.gaussian_filter(z, 0.55, mode='reflect')
    return z


def _density(z):
    med = np.median(z)
    mad = 1.4826 * np.median(np.abs(z - med)) + 1e-9
    mx = nd.maximum_filter(z, size=3, mode='nearest')
    pk = (z == mx) & (z > med + 3.0 * mad)
    k = 20
    cnt = int(pk[k:k + 88, k:k + 88].sum())
    return cnt * 100.0 / (88.0 * 88.0)


def _radial_window(L, sigma, taper_w):
    c = np.arange(L) - (L - 1) / 2.0
    xx, yy = np.meshgrid(c, c)
    r = np.sqrt(xx * xx + yy * yy)
    w = np.exp(-(r * r) / (2.0 * sigma * sigma))
    R = L / 2.0
    s = R - taper_w
    m = (r > s) & (r < R)
    w[m] *= 0.5 * (1.0 + np.cos(np.pi * (r[m] - s) / taper_w))
    w[r >= R] = 0.0
    return w


def _initial(a, b):
    L = 64
    s0 = 32
    ap = a[s0:s0 + L, s0:s0 + L]
    bp = b[s0:s0 + L, s0:s0 + L]
    w = _radial_window(L, 18.0, 6.0)
    sw = w.sum()
    P = w * (ap - (ap * w).sum() / sw)
    Q = w * (bp - (bp * w).sum() / sw)
    n = 64
    FP = np.fft.rfft2(P, s=(n, n))
    FQ = np.fft.rfft2(Q, s=(n, n))
    S = np.fft.irfft2(np.conj(FP) * FQ, s=(n, n))
    sh = np.arange(-12, 13)
    idx = sh % n
    sub = S[np.ix_(idx, idx)]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    dv = int(sh[iy]); du = int(sh[ix])
    yv = dv % n; xu = du % n
    fx, fy = _subpix(S, yv, xu, n)
    return du + fx, dv + fy


def _build_nodes(a, high):
    if high:
        offs = (-16, -8, 0, 8, 16)
        L = 28
        sigma = 7.0
        tw = 4.0
    else:
        offs = (-14, 0, 14)
        L = 36
        sigma = 10.0
        tw = 5.0
    w = _radial_window(L, sigma, tw)
    sw = w.sum()
    half = (L - 1) / 2.0
    nodes = []
    for dy in offs:
        for dx in offs:
            cx = _CX + dx
            cy = _CX + dy
            x0 = int(round(cx - half))
            y0 = int(round(cy - half))
            Ap = a[y0:y0 + L, x0:x0 + L]
            P = w * (Ap - (Ap * w).sum() / sw)
            nP = float(np.sqrt((P * P).sum()) + 1e-12)
            FP = np.fft.rfft2(P, s=(_NFFT, _NFFT))
            X = dx / _SC
            Y = dy / _SC
            des = np.array([1.0, X, Y, X * X, Y * Y, X * Y])
            sp = np.exp(-(dx * dx + dy * dy) / (2.0 * 26.0 * 26.0))
            nodes.append((x0, y0, FP, nP, des, sp))
    return nodes, w, sw, L


def _corr_node(bw, node, w, sw):
    x0, y0, FP, nP, des, sp = node
    Qp = bw[y0:y0 + w.shape[0], x0:x0 + w.shape[1]]
    Q = w * (Qp - (Qp * w).sum() / sw)
    nQ = float(np.sqrt((Q * Q).sum()))
    if nQ < 1e-9:
        return 0.0, 0.0, 0.0
    FQ = np.fft.rfft2(Q, s=(_NFFT, _NFFT))
    S = np.fft.irfft2(np.conj(FP) * FQ, s=(_NFFT, _NFFT))
    sub = S[np.ix_(_IDX, _IDX)]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    dv = int(_SH[iy]); du = int(_SH[ix])
    yv = dv % _NFFT; xu = du % _NFFT
    c0 = float(S[yv, xu])
    if c0 <= 0.0:
        return float(du), float(dv), 0.0
    z = c0 / (nP * nQ)
    z = float(np.clip(z, 0.0, 1.0))
    nb = (float(S[(yv - 1) % _NFFT, xu]) +
          float(S[(yv + 1) % _NFFT, xu]) +
          float(S[yv, (xu - 1) % _NFFT]) +
          float(S[yv, (xu + 1) % _NFFT]))
    sharp = nb / (4.0 * c0 + 1e-12)
    sharp = float(np.clip(sharp, 0.03, 1.0))
    conf = max(z - 0.08, 0.0) * sharp
    fx, fy = _subpix(S, yv, xu, _NFFT)
    return du + fx, dv + fy, conf


def _warp(spl, cu, cv):
    U = cu[0] + cu[1] * _XN + cu[2] * _YN + cu[3] * _X2 + cu[4] * _Y2 + cu[5] * _XY
    V = cv[0] + cv[1] * _XN + cv[2] * _YN + cv[3] * _X2 + cv[4] * _Y2 + cv[5] * _XY
    np.clip(U, -16.0, 16.0, out=U)
    np.clip(V, -16.0, 16.0, out=V)
    return nd.map_coordinates(spl, [_Y + V, _X + U], order=3,
                              prefilter=False, mode='nearest')


def _fit_field(du, dv, conf, des, sp, quad):
    conf = np.asarray(conf, dtype=np.float64)
    W = (conf * conf + 1e-6) * sp
    if W.sum() < 0.003:
        return np.zeros(6), np.zeros(6)
    nc = 6 if quad else 3
    Phi = np.stack([d[:nc] for d in des], axis=0)
    H = Phi.T @ (Phi * W[:, None])
    ru = Phi.T @ (W * np.asarray(du))
    rv = Phi.T @ (W * np.asarray(dv))
    tr = np.trace(H)
    reg = np.zeros((nc, nc))
    for k in range(min(3, nc)):
        reg[k, k] = 1e-6 * tr + 1e-10
    if quad:
        rr = 0.02 * W.sum() + 1e-9
        reg[3, 3] = reg[4, 4] = reg[5, 5] = rr
    H = H + reg
    try:
        bu = np.linalg.solve(H, ru)
        bv = np.linalg.solve(H, rv)
    except np.linalg.LinAlgError:
        bu = np.linalg.lstsq(H, ru, rcond=None)[0]
        bv = np.linalg.lstsq(H, rv, rcond=None)[0]
    fu = np.zeros(6); fv = np.zeros(6)
    fu[:nc] = bu; fv[:nc] = bv
    return fu, fv


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)
    dens = _density(a)
    high = dens > 3.3

    u0, v0 = _initial(a, b)
    cu = np.zeros(6); cv = np.zeros(6)
    cu[0] = float(np.clip(u0, -12.0, 12.0))
    cv[0] = float(np.clip(v0, -12.0, 12.0))

    nodes, w, sw, _ = _build_nodes(a, high)
    des = [nd[4] for nd in nodes]
    sp = np.array([nd[5] for nd in nodes], dtype=np.float64)
    spl = nd.spline_filter(b, order=3, mode='nearest')

    for it in range(3):
        bw = _warp(spl, cu, cv)
        du = np.empty(len(nodes))
        dv = np.empty(len(nodes))
        cf = np.empty(len(nodes))
        for i, nd_i in enumerate(nodes):
            uu, vv, qq = _corr_node(bw, nd_i, w, sw)
            du[i] = uu; dv[i] = vv; cf[i] = qq
        use_quad = bool(high and it >= 1)
        fu, fv = _fit_field(du, dv, cf, des, sp, use_quad)
        nc = 6 if use_quad else 3
        cu[:nc] += fu[:nc]
        cv[:nc] += fv[:nc]
        cu[0] = float(np.clip(cu[0], -14.0, 14.0))
        cv[0] = float(np.clip(cv[0], -14.0, 14.0))
        cu[1:3] = np.clip(cu[1:3], -30.0, 30.0)
        cv[1:3] = np.clip(cv[1:3], -30.0, 30.0)
        if high:
            cu[3:] = np.clip(cu[3:], -30.0, 30.0)
            cv[3:] = np.clip(cv[3:], -30.0, 30.0)

    if high:
        e = 8.25 / (_SC * _SC)
        u = cu[0] + (cu[3] + cu[4]) * e
        v = cv[0] + (cv[3] + cv[4]) * e
    else:
        u = cu[0]
        v = cv[0]
    return float(u), float(v)
