import numpy as np
from scipy import ndimage as nd


def estimate(A, B, G):
    A = np.asarray(A, float); B = np.asarray(B, float); G = np.asarray(G, float)
    n = A.shape[0]; cx = (n - 1) / 2.0; cy = (n - 1) / 2.0

    def prep(I):
        X = I - G
        s = nd.gaussian_filter(X, 0.8)
        return s - nd.gaussian_filter(X, 3.2)

    PA = prep(A); PB = prep(B)

    def detect(D):
        med = np.median(D)
        sig = 1.4826 * np.median(np.abs(D - med)) + 1e-9
        if sig < 1e-6:
            return np.empty(0), np.empty(0), np.empty(0), sig
        mx = nd.maximum_filter(D, size=3, mode='nearest')
        yy, xx = np.nonzero((D == mx) & (D > med + 2.6 * sig))
        ok = (xx > 0) & (xx < n - 1) & (yy > 0) & (yy < n - 1)
        xx, yy = xx[ok], yy[ok]
        if xx.size == 0:
            return np.empty(0), np.empty(0), np.empty(0), sig
        c = D[yy, xx]
        l = D[yy, xx - 1]; r = D[yy, xx + 1]
        u = D[yy - 1, xx]; d = D[yy + 1, xx]
        denx = l - 2 * c + r; deny = u - 2 * c + d
        dx = np.zeros_like(c); dy = np.zeros_like(c)
        okx = denx < -1e-9; oky = deny < -1e-9
        dx[okx] = 0.5 * (l[okx] - r[okx]) / denx[okx]
        dy[oky] = 0.5 * (u[oky] - d[oky]) / deny[oky]
        return xx + np.clip(dx, -.5, .5), yy + np.clip(dy, -.5, .5), c - med, sig

    xa, ya, sa, siga = detect(PA)
    xb, yb, sb, sigb = detect(PB)

    def fallback():
        y, x = np.mgrid[:n, :n]
        w = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 28.0 ** 2))
        a = (PA - PA.mean()) * w
        b = (PB - PB.mean()) * w
        C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
        R = 10
        S = C[n // 2 - R:n // 2 + R + 1, n // 2 - R:n // 2 + R + 1]
        j, i = np.unravel_index(np.argmax(S), S.shape)
        def q(l, c, r):
            den = l - 2 * c + r
            return 0.0 if den >= -1e-9 else float(np.clip(0.5 * (l - r) / den, -.5, .5))
        fx = q(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < S.shape[1] - 1 else 0.0
        fy = q(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < S.shape[0] - 1 else 0.0
        return float(j * 0.0 + i - R + fx), float(j - R + fy)

    if xa.size < 3 or xb.size < 3:
        return fallback()

    ra = np.hypot(xa - cx, ya - cy); rb = np.hypot(xb - cx, yb - cy)
    ia = np.where(ra < 24.0)[0]; ib = np.where(rb < 34.0)[0]
    if ia.size < 3 or ib.size < 3:
        return fallback()
    if ia.size > 350:
        ia = ia[np.argsort(sa[ia])[-350:]]
    if ib.size > 700:
        ib = ib[np.argsort(sb[ib])[-700:]]

    wa = np.exp(-ra[ia] ** 2 / (2 * 12.0 ** 2)) * np.sqrt(np.maximum(sa[ia], 1e-9))
    xbi = xb[ib]; ybi = yb[ib]
    dxs = []; dys = []; ws = []
    for k, idx in enumerate(ia):
        dx = xbi - xa[idx]; dy = ybi - ya[idx]
        ok = (dx * dx + dy * dy) < 100.0
        if np.any(ok):
            dxs.append(dx[ok]); dys.append(dy[ok]); ws.append(np.full(ok.sum(), wa[k]))
    if not dxs:
        return fallback()
    DX = np.concatenate(dxs); DY = np.concatenate(dys); WW = np.concatenate(ws)

    edges = np.linspace(-9.75, 9.75, 40)
    H, _, _ = np.histogram2d(DX, DY, bins=[edges, edges], weights=WW)
    Hs = nd.gaussian_filter(H, 0.9)
    ix, iy = np.unravel_index(np.argmax(Hs), Hs.shape)
    if Hs[ix, iy] <= 0:
        return fallback()

    i0 = max(ix - 1, 0); i1 = min(ix + 2, Hs.shape[0])
    j0 = max(iy - 1, 0); j1 = min(iy + 2, Hs.shape[1])
    P = Hs[i0:i1, j0:j1] - Hs[i0:i1, j0:j1].min()
    if P.sum() > 0:
        yy, xx = np.mgrid[i0:i1, j0:j1]
        sx = (P * xx).sum() / P.sum(); sy = (P * yy).sum() / P.sum()
    else:
        sx, sy = float(ix), float(iy)
    u0 = -9.5 + 0.5 * sx; v0 = -9.5 + 0.5 * sy

    xr = (xa[ia] - cx) / 10.0; yr = (ya[ia] - cy) / 10.0
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0])
    nlast = 0
    for rm in (2.2, 1.6, 1.3):
        pu = p[0] + p[1] * xr + p[2] * yr
        pv = p[3] + p[4] * xr + p[5] * yr
        mu = []; mv = []; mxr = []; myr = []; mw = []
        for k, idx in enumerate(ia):
            d2 = (xbi - (xa[idx] + pu[k])) ** 2 + (ybi - (ya[idx] + pv[k])) ** 2
            j = int(np.argmin(d2))
            if d2[j] < rm * rm:
                mu.append(xbi[j] - xa[idx]); mv.append(ybi[j] - ya[idx])
                mxr.append(xr[k]); myr.append(yr[k]); mw.append(wa[k])
        nlast = len(mu)
        if nlast == 0:
            break
        mu = np.asarray(mu); mv = np.asarray(mv)
        mxr = np.asarray(mxr); myr = np.asarray(myr); mw = np.asarray(mw)
        if nlast < 3:
            sw = mw.sum() + 1e-12
            p = np.array([(mw * mu).sum() / sw, 0.0, 0.0, (mw * mv).sum() / sw, 0.0, 0.0])
            break
        m = nlast
        X = np.zeros((2 * m, 6))
        X[:m, 0] = 1.0; X[:m, 1] = mxr; X[:m, 2] = myr
        X[m:, 3] = 1.0; X[m:, 4] = mxr; X[m:, 5] = myr
        vert = np.concatenate([mu, mv])
        for _ in range(3):
            pu2 = p[0] + p[1] * mxr + p[2] * myr
            pv2 = p[3] + p[4] * mxr + p[5] * myr
            res = np.hypot(mu - pu2, mv - pv2)
            sc = max(0.3, min(2.0, 1.4826 * np.median(res) + 1e-9))
            wr = mw / (1.0 + (res / sc) ** 2)
            ww = np.concatenate([wr, wr])
            Hm = X.T @ (X * ww[:, None])
            rhs = X.T @ (ww * vert)
            sw = wr.sum() + 1e-12
            Hm += np.diag([1e-5 * sw, 1e-2 * sw, 1e-2 * sw,
                           1e-5 * sw, 1e-2 * sw, 1e-2 * sw]) + 1e-9 * np.eye(6)
            p = np.linalg.solve(Hm, rhs)

    if nlast < 4:
        return fallback()
    u = float(np.clip(p[0], -10.0, 10.0))
    v = float(np.clip(p[3], -10.0, 10.0))
    return u, v
