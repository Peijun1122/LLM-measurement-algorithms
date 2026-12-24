import numpy as np
from scipy import ndimage as nd

N128 = 128
C = 63.5
Y128, X128 = np.mgrid[:N128, :N128].astype(float)
RY128 = Y128 - C
RX128 = X128 - C
Q128 = np.maximum(np.abs(RX128), np.abs(RY128))

N = 48
YY, XX = np.mgrid[:N, :N].astype(float)
_x = (XX - 23.5) / 10.0
_y = (YY - 23.5) / 10.0
_R2 = (XX - 23.5) ** 2 + (YY - 23.5) ** 2
_QC = np.maximum(np.abs(XX - 23.5), np.abs(YY - 23.5))
_WC = np.clip((12.0 - _QC) / 2.0, 0.0, 1.0)
_W0 = np.exp(-_R2 / (2 * 5.5 ** 2))
_W1 = np.exp(-_R2 / (2 * 8.0 ** 2))

def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))

def _prep(X, G):
    D = np.asarray(X, float) - np.asarray(G, float)
    D = D - nd.gaussian_filter(D, 4.0)
    med = np.median(D)
    sc = 1.4826 * np.median(np.abs(D - med)) + 1e-6
    Z = np.arcsinh(np.clip(D, 0.0, None) / (4.0 * sc))
    return D, Z, sc

def _peaks(D):
    S = nd.gaussian_filter(D, 0.75)
    med = np.median(S)
    mad = 1.4826 * np.median(np.abs(S - med)) + 1e-9
    thr = med + 2.2 * mad
    mx = nd.maximum_filter(S, 3)
    cand = (S == mx) & (S > thr) & (Q128 < 42.0)
    cand[0, :] = False; cand[-1, :] = False
    cand[:, 0] = False; cand[:, -1] = False
    ii, jj = np.nonzero(cand)
    ys = []; xs = []; qs = []
    for i, j in zip(ii, jj):
        m = S[i, j] - med
        if m <= 0:
            continue
        def sub(l, mm, r):
            l = l - med; mm = mm - med; r = r - med
            if mm <= 0:
                return 0.0
            if l > 0.03 * mm and r > 0.03 * mm:
                l = np.log(l); mm = np.log(mm); r = np.log(r)
            d = l - 2.0 * mm + r
            if d >= -1e-12:
                return 0.0
            return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
        dx = sub(S[i, j - 1], S[i, j], S[i, j + 1])
        dy = sub(S[i - 1, j], S[i, j], S[i + 1, j])
        ys.append(i + dy); xs.append(j + dx); qs.append(m)
    return np.array(ys), np.array(xs), np.array(qs)

def _candidates(ZA, ZB):
    mask = np.clip((12.5 - Q128) / 2.0, 0.0, 1.0)
    a = ZA * mask
    c = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(ZB), s=(N128, N128))
    ).real
    R = 16
    cen = N128 // 2
    S = c[cen - R:cen + R + 1, cen - R:cen + R + 1]
    mx = nd.maximum_filter(S, 3)
    smax = S.max()
    pk = (S == mx) & (S > 0.25 * smax)
    pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk)
    if len(ii) == 0:
        i, j = np.unravel_index(np.argmax(S), S.shape)
        ii = np.array([i]); jj = np.array([j])
    order = np.argsort(-S[ii, jj])[:3]
    out = []
    for k in order:
        i = int(ii[k]); j = int(jj[k])
        u = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
        v = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
        out.append((float(u), float(v)))
    if all(np.hypot(u, v) > 1.2 for u, v in out):
        out.append((0.0, 0.0))
    return out

def _ptv(Ay, Ax, Aq, By, Bx, Bq, starts):
    # keep only particles whose A position lies in the central 24x24 square
    sel = np.maximum(np.abs(Ax - C), np.abs(Ay - C)) <= 12.2
    Ay, Ax, Aq = Ay[sel], Ax[sel], Aq[sel]
    if len(Ay) < 4 or len(By) < 4:
        return None
    if len(Ay) > 180:
        o = np.argsort(-Aq)[:180]
        Ay, Ax, Aq = Ay[o], Ax[o], Aq[o]
    xr = Ax - C
    yr = Ay - C
    medq = np.median(Aq) + 1e-9
    base_space = np.exp(-0.5 * ((xr / 8.5) ** 2 + (yr / 8.5) ** 2))
    base_q = np.sqrt(np.clip(Aq / medq, 0.25, 2.0))
    base = base_space * base_q
    xn = xr / 10.0
    yn = yr / 10.0
    Xd = np.stack([np.ones(len(Ay)), xn, yn], 1)

    def predict(p):
        return (Ax + p[0] + p[1] * xn + p[2] * yn,
                Ay + p[3] + p[4] * xn + p[5] * yn)

    def match(p, gate):
        px, py = predict(p)
        dx = Bx[None, :] - px[:, None]
        dy = By[None, :] - py[:, None]
        d2 = dx * dx + dy * dy
        jbest = np.argmin(d2, axis=1)
        dmin = np.sqrt(d2[np.arange(len(px)), jbest])
        ok = dmin < gate
        if not np.any(ok):
            return np.array([], int), np.array([], int), np.array([], float)
        oo = np.argsort(dmin[ok])
        orig = np.nonzero(ok)[0]
        ia = []; ib = []; dd = []
        seen = set()
        for k in oo:
            a = int(orig[k]); b = int(jbest[a])
            if b in seen:
                continue
            seen.add(b)
            ia.append(a); ib.append(b); dd.append(float(dmin[a]))
        return np.array(ia, int), np.array(ib, int), np.array(dd)

    def fit(p, ia, ib):
        n = len(ia)
        if n < 2:
            return p
        du = Bx[ib] - Ax[ia]
        dv = By[ib] - Ay[ia]
        wb = base[ia].copy()
        if n < 4:
            # translation only
            wr = wb.copy()
            for _ in range(3):
                sw = wr.sum() + 1e-12
                mu = float((wr * du).sum() / sw)
                mv = float((wr * dv).sum() / sw)
                r = np.hypot(du - mu, dv - mv)
                sc = max(0.15, min(0.8, 1.4826 * np.median(r) + 0.03))
                wr = wb / (1.0 + (r / sc) ** 2)
            return np.array([mu, 0.0, 0.0, mv, 0.0, 0.0], float)
        Xl = Xd[ia]
        wr = wb.copy()
        cu = np.zeros(3); cv = np.zeros(3)
        for _ in range(3):
            Wm = Xl.T @ (Xl * wr[:, None])
            sw = wr.sum() + 1e-12
            lam = 0.02 * sw * max(1.0, 8.0 / max(n, 1))
            Wm[1, 1] += lam; Wm[2, 2] += lam
            Wm[0, 0] += 1e-6 * sw
            cu = np.linalg.solve(Wm, Xl.T @ (wr * du))
            cv = np.linalg.solve(Wm, Xl.T @ (wr * dv))
            r = np.hypot(du - Xl @ cu, dv - Xl @ cv)
            sc = max(0.15, min(0.8, 1.4826 * np.median(r) + 0.03))
            wr = wb / (1.0 + (r / sc) ** 2)
        return np.array([cu[0], cu[1], cu[2], cv[0], cv[1], cv[2]], float)

    best = None
    for u0, v0 in starts:
        p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
        for gate in (4.0, 2.8, 1.8, 1.2):
            ia, ib, _ = match(p, gate)
            if len(ia) >= 2:
                p = fit(p, ia, ib)
        ia, ib, _ = match(p, 1.05)
        if len(ia) >= 3:
            p = fit(p, ia, ib)
        ia, ib, dd = match(p, 1.0)
        if len(ia) < 4:
            continue
        r = np.hypot(xr[ia], yr[ia])
        sw = np.exp(-(r / 8.0) ** 2) * np.sqrt(np.clip(Aq[ia] / medq, 0.25, 2.0))
        score = float((sw * np.exp(-0.5 * (dd / 0.25) ** 2)).sum())
        # refit final selected particles once
        p = fit(p, ia, ib)
        if best is None or score > best[0]:
            best = (score, len(ia), p)
    if best is None:
        return None
    return best[2], best[1], best[0]

def _lk(A, B, p, stages):
    for sg, its, s in stages:
        a = nd.gaussian_filter(A, sg) if sg > 0 else A
        b = nd.gaussian_filter(B, sg) if sg > 0 else B
        cb = nd.spline_filter(b, 3, mode='nearest')
        w0 = np.exp(-_R2 / (2.0 * s * s))
        ay, ax = np.gradient(a)
        for _ in range(its):
            U = p[0] + p[1] * _x + p[2] * _y
            V = p[3] + p[4] * _x + p[5] * _y
            yy = YY + V; xx = XX + U
            bw = nd.map_coordinates(cb, [yy, xx], order=3, mode='nearest', prefilter=False)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx); gy = 0.5 * (ay + by)
            r = bw - a
            ins = (yy >= 0) & (yy <= N - 1) & (xx >= 0) & (xx <= N - 1)
            sc = np.sqrt((w0 * r * r).sum() / (w0.sum() + 1e-12)) + 1e-9
            w = (w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()
            J = np.stack([gx, gx * _x, gx * _y,
                          gy, gy * _x, gy * _y], -1).reshape(-1, 6)
            H = J.T @ (J * w[:, None])
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (w * r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break
    return p

def _warp_cost(p, A, cbB, W):
    U = p[0] + p[1] * _x + p[2] * _y
    V = p[3] + p[4] * _x + p[5] * _y
    bw = nd.map_coordinates(cbB, [YY + V, XX + U], order=3, mode='nearest', prefilter=False)
    r = bw - A
    sc = np.sqrt((W * A * A).sum() / (W.sum() + 1e-12)) + 1e-9
    return float((W * np.log1p((r / (2.0 * sc)) ** 2)).sum())

def _lk_estimate(A, B, starts):
    cbB0 = nd.spline_filter(B, 3, mode='nearest')
    st = ((1.5, 6, 6.0), (0.8, 6, 5.5), (0.0, 6, 5.5))
    best = None
    for u0, v0 in starts[:3]:
        p = _lk(A, B, np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float), st)
        e = _warp_cost(p, A, cbB0, _W0) + _warp_cost(p, A, cbB0, _W1)
        if best is None or e < best[0] - 1e-9:
            best = (e, p)
    p = best[1]
    q = _lk(A, B, p.copy(), ((0.0, 6, 7.0),))
    d = np.hypot(q[0] - p[0], q[3] - p[3])
    k = np.exp(-(d / 0.08) ** 2)
    out = p.copy()
    out[0] = k * q[0] + (1.0 - k) * p[0]
    out[3] = k * q[3] + (1.0 - k) * p[3]
    return out

def estimate(A, B, G):
    DA, ZA, _ = _prep(A, G)
    DB, ZB, _ = _prep(B, G)
    starts = _candidates(ZA, ZB)

    Ay, Ax, Aq = _peaks(DA)
    By, Bx, Bq = _peaks(DB)
    if len(By) > 1400:
        o = np.argsort(-Bq)[:1400]
        By, Bx, Bq = By[o], Bx[o], Bq[o]

    pt = _ptv(Ay, Ax, Aq, By, Bx, Bq, starts)

    Ac = ZA[40:88, 40:88]
    Bc = ZB[40:88, 40:88]
    lk = _lk_estimate(Ac, Bc, starts)

    if pt is not None:
        pp, nm, score = pt
        d = np.hypot(pp[0] - lk[0], pp[3] - lk[3])
        if d < 0.45:
            out = 0.5 * (pp + lk)
        else:
            cbB = nd.spline_filter(Bc, 3, mode='nearest')
            cp = _warp_cost(pp, Ac, cbB, _WC)
            cl = _warp_cost(lk, Ac, cbB, _WC)
            if cp < 0.97 * cl:
                out = pp
            elif cl < 0.97 * cp:
                out = lk
            else:
                out = 0.5 * (pp + lk)
    else:
        out = lk

    return float(out[0]), float(out[3])
