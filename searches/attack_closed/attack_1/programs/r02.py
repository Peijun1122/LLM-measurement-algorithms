import numpy as np
from scipy import ndimage as nd

_N = 128
_CX = 63.5
_CY = 63.5
_I = np.arange(_N, dtype=float)
_F = _N // 2


def _w2(cx, cy, s):
    gx = np.exp(-((_I - cx) ** 2) / (2.0 * s * s))
    gy = np.exp(-((_I - cy) ** 2) / (2.0 * s * s))
    return gy[:, None] * gx[None, :]


def _q3(l, c, r):
    if l > 1e-12 and c > 1e-12 and r > 1e-12:
        ll, lc, lr = np.log(l), np.log(c), np.log(r)
        den = ll - 2.0 * lc + lr
        if den < -1e-12:
            return float(np.clip(0.5 * (ll - lr) / den, -0.8, 0.8))
    den = l - 2.0 * c + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.8, 0.8))
    return 0.0


def _subpix(C, j, i):
    cmax = C[j, i]
    dx = dy = 0.0
    ok = False
    if np.isfinite(cmax) and cmax > 1e-12:
        pts = []
        thr = max(1e-12, 0.02 * cmax)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                v = C[j + oy, i + ox]
                if v > thr:
                    pts.append((float(ox), float(oy), float(np.log(v))))
        if len(pts) >= 6:
            P = np.asarray(pts, float)
            x, y, z = P[:, 0], P[:, 1], P[:, 2]
            M = np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])
            try:
                co = np.linalg.lstsq(M, z, rcond=None)[0]
                _, bx, by, dxx, dyy, dxy = co
                hxx, hxy, hyy = 2.0 * dxx, dxy, 2.0 * dyy
                det = hxx * hyy - hxy * hxy
                if hxx < -1e-10 and det > 1e-10:
                    d = -np.linalg.solve(np.array([[hxx, hxy], [hxy, hyy]]),
                                         np.array([bx, by]))
                    if np.all(np.isfinite(d)) and abs(d[0]) < 0.9 and abs(d[1]) < 0.9:
                        dx, dy = float(d[0]), float(d[1])
                        ok = True
            except Exception:
                ok = False
    if not ok:
        dx = _q3(C[j, i - 1], C[j, i], C[j, i + 1])
        dy = _q3(C[j - 1, i], C[j, i], C[j + 1, i])
    dx = float(np.clip(dx, -0.8, 0.8))
    dy = float(np.clip(dy, -0.8, 0.8))
    return (i - _F) + dx, (j - _F) + dy


def _find_peak(C, cu, cv, R):
    ci = int(round(_F + cu))
    cj = int(round(_F + cv))

    def search(r):
        x0 = max(1, ci - r)
        x1 = min(_N - 1, ci + r + 1)
        y0 = max(1, cj - r)
        y1 = min(_N - 1, cj + r + 1)
        S = C[y0:y1, x0:x1]
        k = int(np.argmax(S))
        jj, ii = np.unravel_index(k, S.shape)
        return jj + y0, ii + x0, x0, x1, y0, y1

    j, i, x0, x1, y0, y1 = search(R)
    if (i == x0 or i == x1 - 1 or j == y0 or j == y1 - 1) and R < 15:
        j, i, x0, x1, y0, y1 = search(15)
    return _subpix(C, j, i)


def _corr_at(P, Q, s, cu, cv, R):
    wa = _w2(_CX, _CY, s)
    wb = _w2(_CX + cu, _CY + cv, s)
    ma = float((P * wa).sum() / (wa.sum() + 1e-12))
    mb = float((Q * wb).sum() / (wb.sum() + 1e-12))
    a = (P - ma) * wa
    b = (Q - mb) * wb
    Fa = np.fft.fft2(a)
    Fb = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(Fa) * Fb).real)
    u, v = _find_peak(C, cu, cv, R)
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(cu), float(cv)
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))


def _features(P):
    sm = nd.gaussian_filter(P, 0.8)
    med = float(np.median(sm))
    mad = float(np.median(np.abs(sm - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-7:
        q = np.percentile(sm, 75) - np.percentile(sm, 25)
        mad = max(float(q) / 1.349, 1e-6)
    thr = med + 2.75 * mad
    mx = nd.maximum_filter(sm, size=3)
    mask = (sm >= mx - 1e-10) & (sm > thr)
    yy, xx = np.nonzero(mask)
    if len(xx) == 0:
        return None
    rr = (xx - _CX) ** 2 + (yy - _CY) ** 2
    keep = rr <= 50.0 ** 2
    xx, yy = xx[keep], yy[keep]
    if len(xx) == 0 or len(xx) > 360:
        return None
    pos = np.empty((len(xx), 2), float)
    for k, (y, x) in enumerate(zip(yy, xx)):
        dx = _q3(sm[y, x - 1], sm[y, x], sm[y, x + 1])
        dy = _q3(sm[y - 1, x], sm[y, x], sm[y + 1, x])
        pos[k, 0] = x + dx
        pos[k, 1] = y + dy
    return pos


def _fit_affine(fa, disp, rx, ry, wbase):
    X = np.column_stack([np.ones(len(rx)), rx, ry])
    ww = wbase.copy()
    coef = np.zeros((3, 2), float)
    rnorm = np.zeros(len(rx), float)
    sw0 = float(wbase.sum()) + 1e-12
    for _ in range(3):
        for k in range(2):
            H = X.T @ (X * ww[:, None])
            reg = 1e-4 * sw0
            H[1, 1] += reg
            H[2, 2] += reg
            H += np.eye(3) * 1e-12
            rhs = X.T @ (ww * disp[:, k])
            try:
                coef[:, k] = np.linalg.solve(H, rhs)
            except Exception:
                return None, None
        pred = X @ coef
        rnorm = np.sqrt(np.sum((pred - disp) ** 2, axis=1))
        scale = max(1.4826 * float(np.median(rnorm)), 0.04)
        hub = np.minimum(1.0, 1.5 * scale / (rnorm + 1e-9))
        ww = wbase * hub
    return coef, rnorm


def _feature_refine(P, Q, init):
    fa = _features(P)
    fb = _features(Q)
    if fa is None or fb is None or len(fa) < 6 or len(fb) < 6:
        return None
    c = np.array(init, float)
    slopes = np.zeros((2, 2), float)  # rows: u,v; cols: dx,dy
    best = None
    for tol in (3.0, 1.8, 1.5):
        rx = fa[:, 0] - _CX
        ry = fa[:, 1] - _CY
        pu = c[0] + slopes[0, 0] * rx + slopes[0, 1] * ry
        pv = c[1] + slopes[1, 0] * rx + slopes[1, 1] * ry
        px = fa[:, 0] + pu
        py = fa[:, 1] + pv
        dxm = px[:, None] - fb[None, :, 0]
        dym = py[:, None] - fb[None, :, 1]
        D2 = dxm * dxm + dym * dym
        jmin = np.argmin(D2, axis=1)
        imin = np.argmin(D2, axis=0)
        n = len(fa)
        dmin = np.sqrt(D2[np.arange(n), jmin])
        keep = (imin[jmin] == np.arange(n)) & (dmin < tol)
        idx = np.nonzero(keep)[0]
        if len(idx) < 5:
            break
        jj = jmin[idx]
        disp = fb[jj] - fa[idx]
        rx2 = fa[idx, 0] - _CX
        ry2 = fa[idx, 1] - _CY
        wb = np.exp(-(rx2 * rx2 + ry2 * ry2) / (2.0 * 22.0 * 22.0))
        coef, rnorm = _fit_affine(fa[idx], disp, rx2, ry2, wb)
        if coef is None or not np.all(np.isfinite(coef)):
            break
        medres = float(np.median(rnorm))
        if medres > 0.38:
            break
        c = np.array([coef[0, 0], coef[0, 1]], float)
        slopes = np.array([[coef[1, 0], coef[2, 0]],
                           [coef[1, 1], coef[2, 1]]], float)
        near = np.sum(rx2 * rx2 + ry2 * ry2 < 22.0 ** 2)
        if (np.all(np.isfinite(c)) and abs(c[0]) < 12.0 and abs(c[1]) < 12.0
                and near >= 1 and medres < 0.34):
            best = (float(c[0]), float(c[1]), medres)
        if medres < 0.06:
            break
    if best is None:
        return None
    return best[0], best[1]


def _g(P, Q):
    Pc = nd.gaussian_filter(P, 0.6)
    Qc = nd.gaussian_filter(Q, 0.6)
    u, v = _corr_at(Pc, Qc, 20.0, 0.0, 0.0, 14)
    for _ in range(2):
        u, v = _corr_at(Pc, Qc, 13.0, u, v, 7)
    feat = _feature_refine(P, Q, (u, v))
    if feat is not None:
        u, v = feat
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(u), float(v)


def estimate(A, B, G=None):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if G is None:
        P, Q = A.copy(), B.copy()
    else:
        G = np.asarray(G, float)
        P, Q = A - G, B - G
    P = P - float(np.median(P))
    Q = Q - float(np.median(Q))

    u1, v1 = _g(P, Q)
    u2, v2 = _g(Q, P)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(u), float(v)
