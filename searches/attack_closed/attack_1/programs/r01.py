import numpy as np

_N = 128
_C = (_N - 1) / 2.0
_Y, _X = np.mgrid[: _N, : _N].astype(float)
_F = _N // 2


def _weight(cx, cy, sig):
    return np.exp(-((_X - cx) ** 2 + (_Y - cy) ** 2) / (2.0 * sig * sig))


def _q3(l, c, r):
    if l > 0.0 and c > 0.0 and r > 0.0:
        ll, lc, lr = np.log(l), np.log(c), np.log(r)
        den = ll - 2.0 * lc + lr
        if den < -1e-12:
            return float(np.clip(0.5 * (ll - lr) / den, -0.75, 0.75))
    den = l - 2.0 * c + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.75, 0.75))
    return 0.0


def _subpix(C, j, i):
    cmax = C[j, i]
    dx = dy = 0.0
    ok = False

    if np.isfinite(cmax) and cmax > 0.0:
        pts = []
        thr = max(1e-12, 0.02 * cmax)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                v = C[j + oy, i + ox]
                if v > thr:
                    pts.append((float(ox), float(oy), float(np.log(v))))
        if len(pts) >= 6:
            P = np.array(pts, float)
            x, y, z = P[:, 0], P[:, 1], P[:, 2]
            M = np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])
            try:
                co = np.linalg.lstsq(M, z, rcond=None)[0]
                _, bx, by, dxx, dyy, dxy = co
                hxx, hxy, hyy = 2.0 * dxx, dxy, 2.0 * dyy
                det = hxx * hyy - hxy * hxy
                if hxx < -1e-10 and det > 1e-10:
                    d = -np.linalg.solve(np.array([[hxx, hxy], [hxy, hyy]]), np.array([bx, by]))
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


def _find_peak(C, cu, cv, radius):
    ci = int(np.floor(_F + cu + 0.5))
    cj = int(np.floor(_F + cv + 0.5))

    def search(R):
        x0 = max(1, ci - R)
        x1 = min(_N - 1, ci + R + 1)
        y0 = max(1, cj - R)
        y1 = min(_N - 1, cj + R + 1)
        S = C[y0:y1, x0:x1]
        k = int(np.argmax(S))
        jj, ii = np.unravel_index(k, S.shape)
        return jj + y0, ii + x0, x0, x1, y0, y1

    j, i, x0, x1, y0, y1 = search(radius)
    if (i == x0 or i == x1 - 1 or j == y0 or j == y1 - 1) and radius < 14:
        j, i, x0, x1, y0, y1 = search(14)
    return _subpix(C, j, i)


def _corr(P, Q, cxa, cya, cxb, cyb, sig, cu, cv, radius):
    wa = _weight(cxa, cya, sig)
    wb = _weight(cxb, cyb, sig)
    pa = P * wa
    pb = Q * wb
    ma = pa.sum() / (wa.sum() + 1e-12)
    mb = pb.sum() / (wb.sum() + 1e-12)
    a = pa - ma * wa
    b = pb - mb * wb

    Fa = np.fft.fft2(a)
    Fb = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(Fa) * Fb).real)
    return _find_peak(C, cu, cv, radius)


def _alpha_from_disp(du, dv):
    m = float(np.hypot(du, dv))
    # Symmetric midpoint for the 1..2 px residual (exact swap antisymmetry).
    # For larger recorded motions use alpha ~ K/m so shear sampling bias is similar.
    small = 0.5
    large = min(0.5, 0.75 / max(m, 0.5))
    t = 0.5 * (1.0 + np.tanh((m - 2.6) / 0.22))
    return float(small * (1.0 - t) + large * t)


def estimate(A, B, G=None):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if G is None:
        P, Q = A - A.mean(), B - B.mean()
    else:
        G = np.asarray(G, float)
        P = A - G
        Q = B - G

    # Broad initial estimate from centred windows.
    u, v = _corr(P, Q, _C, _C, _C, _C, 17.0, 0.0, 0.0, 14)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0

    # Two refinement passes: offset windows follow the measured displacement,
    # with the adaptive centre weighting described above.
    for _ in range(2):
        al = _alpha_from_disp(u, v)
        ax = _C - al * u
        ay = _C - al * v
        bx = _C + (1.0 - al) * u
        by = _C + (1.0 - al) * v
        nu, nv = _corr(P, Q, ax, ay, bx, by, 15.0, u, v, 7)
        if np.isfinite(nu) and np.isfinite(nv):
            u, v = nu, nv

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(u), float(v)
