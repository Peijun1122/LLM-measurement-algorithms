import numpy as np
from scipy import ndimage as nd
from scipy import signal


def _preprocess(X, G):
    X = np.asarray(X, float)
    G = np.asarray(G, float)
    xm, gm = float(np.median(X)), float(np.median(G))
    x = (X - xm).ravel()
    g = (G - gm).ravel()
    gg = float(g @ g)
    alpha = 1.0 if gg < 1e-8 else float(np.clip((g * x).sum() / (gg + 1e-12), 0.2, 3.0))
    beta = 0.0
    for _ in range(3):
        r = x - alpha * g - beta
        sig = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
        w = 1.0 / (1.0 + (r / (2.2 * sig)) ** 2)
        w *= np.where(r > 1.2 * sig, 1.0 / (1.0 + (r / (1.6 * sig)) ** 2), 1.0)
        sw = float(w.sum())
        sg = float((w * g).sum())
        sg2 = float((w * g * g).sum())
        sx = float((w * x).sum())
        sgx = float((w * g * x).sum())
        det = sw * sg2 - sg * sg
        scale = abs(sw * sg2) + abs(sg * sg) + 1e-30
        if det > 1e-10 * scale:
            alpha = float(np.clip((sw * sgx - sg * sx) / det, 0.2, 3.0))
            beta = float((sg2 * sx - sg * sgx) / det)
    out = X - (xm + alpha * (G - gm) + beta)
    out -= np.median(out)
    return out


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.8, 0.8))


def _subpix(C, j, i):
    Z = C[j - 1:j + 2, i - 1:i + 2].ravel()
    gy, gx = np.mgrid[-1:2, -1:2]
    gx = gx.ravel().astype(float)
    gy = gy.ravel().astype(float)
    B = np.column_stack([np.ones(9), gx, gy, gx * gx, gx * gy, gy * gy])
    sx = sy = 0.0
    try:
        co = np.linalg.lstsq(B, Z, rcond=None)[0]
        b, c, d, e, f = co[1], co[2], co[3], co[4], co[5]
        H = np.array([[2.0 * d, e], [e, 2.0 * f]], float)
        det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
        if d < 0.0 and f < 0.0 and det > 1e-14:
            q = np.linalg.solve(H, np.array([-b, -c], float))
            sx, sy = float(q[0]), float(q[1])
        if (not np.isfinite(sx)) or (not np.isfinite(sy)) or abs(sx) > 0.85 or abs(sy) > 0.85:
            sx = _parab(C[j, i - 1], C[j, i], C[j, i + 1])
            sy = _parab(C[j - 1, i], C[j, i], C[j + 1, i])
    except Exception:
        sx = _parab(C[j, i - 1], C[j, i], C[j, i + 1])
        sy = _parab(C[j - 1, i], C[j, i], C[j + 1, i])
    return float(np.clip(sx, -0.8, 0.8)), float(np.clip(sy, -0.8, 0.8))


def _peak_list(C):
    n = C.shape[0]
    c0 = n // 2
    R = 11
    sub = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1].copy()
    sd = float(np.std(C)) + 1e-12
    med = float(np.median(C))
    out = []
    tmp = sub.copy()
    for k in range(2):
        jj, ii = np.unravel_index(np.argmax(tmp), tmp.shape)
        if tmp[jj, ii] < -1e8:
            break
        j, i = c0 - R + jj, c0 - R + ii
        peak = float(C[j, i])
        sx, sy = _subpix(C, j, i)
        du = float(i - c0) + sx
        dv = float(j - c0) + sy
        tmp[max(0, jj - 2):min(tmp.shape[0], jj + 3),
            max(0, ii - 2):min(tmp.shape[1], ii + 3)] = -1e9
        second = float(tmp.max()) if tmp.size else -1e9
        q = max(0.0, (peak - max(second, med)) / sd)
        if jj <= 0 or jj >= 2 * R or ii <= 0 or ii >= 2 * R:
            q *= 0.05
        if np.isfinite(du) and np.isfinite(dv) and q > 0.15:
            out.append((du, dv, q))
        if k == 0 and q < 0.8:
            break
    return out


def _weighted_median(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    if cw.size == 0 or cw[-1] <= 0.0:
        return float(np.median(v))
    k = int(np.searchsorted(cw, 0.5 * cw[-1]))
    k = min(max(k, 0), len(o) - 1)
    return float(v[o[k]])


def _phase_candidates(a, b):
    n = a.shape[0]
    cx = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    R2 = (X - cx) ** 2 + (Y - cx) ** 2
    fx = np.fft.fftfreq(n)[None, :]
    fy = np.fft.fftfreq(n)[:, None]
    fr = np.sqrt(fx * fx + fy * fy)
    H = np.exp(-((fr / 0.42) ** 4)) * (1.0 - np.exp(-((fr / 0.018) ** 2)))
    H[0, 0] = 0.0

    out = []
    prim = []
    for sigma in (5.4, 7.3, 10.2, 14.5):
        win = np.exp(-R2 / (2.0 * sigma * sigma))
        FA = np.fft.fft2(a * win)
        FB = np.fft.fft2(b * win)
        P = np.conj(FA) * FB
        mag = np.abs(P)
        eps = 1e-3 * (float(np.median(mag)) + 1e-12)
        C = np.fft.fftshift(np.fft.ifft2(P / ((mag + eps) ** 0.55) * H).real)
        peaks = _peak_list(C)
        for k, (du, dv, q) in enumerate(peaks):
            du = float(np.clip(du, -10.5, 10.5))
            dv = float(np.clip(dv, -10.5, 10.5))
            wgt = float(np.sqrt(12.0 / sigma) * (0.25 + min(q, 25.0)))
            out.append((du, dv, wgt))
            if k == 0:
                prim.append((du, dv, wgt))

    if not out:
        return [(0.0, 0.0, 0.0)]
    if prim:
        arr = np.asarray(prim, float)
        uu, vv, ww = arr[:, 0], arr[:, 1], arr[:, 2]
        um = _weighted_median(uu, ww)
        vm = _weighted_median(vv, ww)
        dist = np.sqrt((uu - um) ** 2 + (vv - vm) ** 2)
        wf = ww / (1.0 + (dist / 0.75) ** 2)
        sw = float(wf.sum()) + 1e-12
        out.append((float(np.clip((wf * uu).sum() / sw, -10.5, 10.5)),
                    float(np.clip((wf * vv).sum() / sw, -10.5, 10.5)),
                    float(ww.sum())))
    else:
        out.append((0.0, 0.0, 0.0))
    return out


def _direct_local(a, b, w, R=9):
    n = a.shape[0]
    start = n // 2 - w // 2
    y0 = start - R
    x0 = start - R
    if y0 < 0 or x0 < 0 or y0 + w + 2 * R > n or x0 + w + 2 * R > n:
        return None

    T = a[start:start + w, start:start + w].astype(float)
    yy, xx = np.mgrid[:w, :w].astype(float)
    cc = (w - 1) / 2.0
    sg = max(w * 0.30, 2.0)
    winW = np.exp(-((xx - cc) ** 2 + (yy - cc) ** 2) / (2.0 * sg * sg))
    sw = float(winW.sum()) + 1e-12
    T0 = T - float((winW * T).sum() / sw)
    varA = float((winW * T0 * T0).sum())
    if varA < 1e-12:
        return None
    wT0 = winW * T0

    reg = b[y0:y0 + w + 2 * R, x0:x0 + w + 2 * R].astype(float)
    K1 = winW[::-1, ::-1]
    K2 = wT0[::-1, ::-1]
    try:
        s1 = signal.fftconvolve(reg, K1, mode='valid')
        s2 = signal.fftconvolve(reg * reg, K1, mode='valid')
        num = signal.fftconvolve(reg, K2, mode='valid')
    except Exception:
        return None
    if s1.shape != (2 * R + 1, 2 * R + 1):
        return None
    varB = np.maximum(s2 - s1 * s1 / sw, 1e-12)
    corr = np.clip(num / np.sqrt(varA * varB), -1.0, 1.0)

    j, i = np.unravel_index(np.argmax(corr), corr.shape)
    if j <= 0 or j >= 2 * R or i <= 0 or i >= 2 * R:
        return None
    peak = float(corr[j, i])
    if not np.isfinite(peak) or peak < 0.06:
        return None
    sx, sy = _subpix(corr, j, i)
    du = float(i - R) + sx
    dv = float(j - R) + sy
    if abs(du) > 9.8 or abs(dv) > 9.8:
        return None
    tmp = corr.copy()
    tmp[max(0, j - 2):min(corr.shape[0], j + 3),
        max(0, i - 2):min(corr.shape[1], i + 3)] = -1e9
    second = float(tmp.max())
    gap = max(0.0, peak - second)
    if gap < 0.015 and peak < 0.35:
        return None
    return float(du), float(dv)


def _basis10(X, Y, cx, cy):
    xx = (X - cx) / 10.0
    yy = (Y - cy) / 10.0
    b = np.empty(X.shape + (10,), float)
    b[..., 0] = 1.0
    b[..., 1] = xx
    b[..., 2] = yy
    b[..., 3] = xx * xx
    b[..., 4] = xx * yy
    b[..., 5] = yy * yy
    b[..., 6] = xx * xx * xx
    b[..., 7] = xx * xx * yy
    b[..., 8] = xx * yy * yy
    b[..., 9] = yy * yy * yy
    return b


def _gn_refine(seed, Y, X, basis, aa0, aa1, bspl0, bspl1, weights, n):
    p = np.zeros(20, float)
    p[0], p[10] = float(seed[0]), float(seed[1])
    quad_active = [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15]
    stages = [
        (1, 0, [0, 10], 2),
        (0, 1, [0, 1, 2, 10, 11, 12], 3),
        (0, 2, quad_active, 3),
        (0, 3, list(range(20)), 2),
        (0, 4, quad_active, 2),
    ]
    quad = {3, 4, 5, 13, 14, 15}
    cubic = {6, 7, 8, 9, 16, 17, 18, 19}
    linear = {1, 2, 11, 12}
    records = []

    for st, (sm, wi, active, iters) in enumerate(stages):
        aa = aa1 if sm else aa0
        bspl = bspl1 if sm else bspl0
        w0 = weights[wi]

        for _ in range(iters):
            U = np.zeros(X.shape, float)
            V = np.zeros(X.shape, float)
            for k in range(10):
                U += p[k] * basis[..., k]
                V += p[10 + k] * basis[..., k]
            yy, xx = Y + V, X + U
            valid = (yy >= 0.0) & (yy <= n - 1.0) & (xx >= 0.0) & (xx <= n - 1.0)
            if int(valid.sum()) < 8:
                break
            bw = nd.map_coordinates(bspl, [yy, xx], order=3,
                                    prefilter=False, mode='nearest')
            gy, gx = np.gradient(bw)
            wbase = w0 * valid.astype(float)
            if float(wbase.sum()) < 1e-9:
                break

            wcur = wbase.copy()
            g, h = 1.0, 0.0
            r = bw - aa
            for rr in range(2):
                sw = float(wcur.sum()) + 1e-12
                sb = float((wcur * bw).sum())
                sa = float((wcur * aa).sum())
                sbb = float((wcur * bw * bw).sum())
                sba = float((wcur * bw * aa).sum())
                det = sw * sbb - sb * sb
                if det > 1e-18 * (abs(sw * sbb) + abs(sb * sb) + 1e-30):
                    g = float(np.clip((sw * sba - sb * sa) / det, 0.35, 2.8))
                h = float(np.clip((sa - g * sb) / sw, -2.0, 2.0))
                r = g * bw + h - aa
                if rr == 0:
                    rv = r[valid]
                    if rv.size > 8:
                        med = float(np.median(rv))
                        sc = max(1.4826 * float(np.median(np.abs(rv - med))), 1e-4)
                        wcur = wbase / (1.0 + (r / (3.0 * sc)) ** 2)
                    else:
                        wcur = wbase

            sw = float(wcur.sum()) + 1e-12
            sb = float((wcur * bw).sum())
            sa = float((wcur * aa).sum())
            sbb = float((wcur * bw * bw).sum())
            sba = float((wcur * bw * aa).sum())
            det = sw * sbb - sb * sb
            if det > 1e-18 * (abs(sw * sbb) + abs(sb * sb) + 1e-30):
                g = float(np.clip((sw * sba - sb * sa) / det, 0.35, 2.8))
            h = float(np.clip((sa - g * sb) / sw, -2.0, 2.0))
            r = g * bw + h - aa

            cols = []
            for idx in active:
                if idx < 10:
                    cols.append((g * gx * basis[..., idx]).ravel())
                else:
                    cols.append((g * gy * basis[..., idx - 10]).ravel())
            J = np.stack(cols, axis=1)
            wv = wcur.ravel()
            rv = r.ravel()
            H = J.T @ (J * wv[:, None])
            rhs = J.T @ (wv * rv)

            trans_cols = [k for k, idx in enumerate(active) if idx in (0, 10)]
            if trans_cols:
                base = max(float(np.mean([H[k, k] for k in trans_cols])), 1e-8)
            else:
                base = max(float(np.mean(np.diag(H))), 1e-8)

            for k, idx in enumerate(active):
                add = 1e-4 * base
                pen = 0.05 * base if idx in quad else (0.35 * base if idx in cubic else 0.0)
                H[k, k] += add + pen
                if pen > 0.0:
                    rhs[k] += pen * p[idx]

            try:
                dp = -np.linalg.solve(H, rhs)
            except Exception:
                try:
                    dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
                except Exception:
                    break
            if not np.all(np.isfinite(dp)):
                break

            mx = 0.0
            for k, idx in enumerate(active):
                if idx in (0, 10):
                    d = float(np.clip(dp[k], -0.8, 0.8))
                elif idx in linear:
                    d = float(np.clip(dp[k], -0.18, 0.18))
                elif idx in quad:
                    d = float(np.clip(dp[k], -0.045, 0.045))
                else:
                    d = float(np.clip(dp[k], -0.020, 0.020))
                p[idx] += d
                mx = max(mx, abs(d))

            p[0] = float(np.clip(p[0], -11.0, 11.0))
            p[10] = float(np.clip(p[10], -11.0, 11.0))
            for idx in linear:
                p[idx] = float(np.clip(p[idx], -3.0, 3.0))
            for idx in quad:
                p[idx] = float(np.clip(p[idx], -1.2, 1.2))
            for idx in cubic:
                p[idx] = float(np.clip(p[idx], -0.12, 0.12))
            if mx < 7e-4:
                break

        records.append(p.copy())
    return records


def _field_mean(p):
    mu = p[0] + (p[3] + p[5]) * 0.0825
    mv = p[10] + (p[13] + p[15]) * 0.0825
    return float(mu), float(mv)


def _residual_translate(a, bspl, p, basis, Y, X, w0):
    ru = rv = 0.0
    Ap = a[Y.shape[0] * 0 + int(Y[0, 0]):int(Y[-1, 0]) + 1,
           int(X[0, 0]):int(X[-1, 0]) + 1]
    R2 = None
    for it in range(2):
        U = np.zeros(Y.shape, float)
        V = np.zeros(Y.shape, float)
        for k in range(10):
            U += p[k] * basis[..., k]
            V += p[10 + k] * basis[..., k]
        bw = nd.map_coordinates(bspl, [Y + V + rv, X + U + ru],
                                order=3, prefilter=False, mode='nearest')
        gy, gx = np.gradient(bw)
        wcur = w0.copy()
        g, h = 1.0, 0.0
        r = bw - Ap
        for rr in range(2):
            sw = float(wcur.sum()) + 1e-12
            sb = float((wcur * bw).sum())
            sa = float((wcur * Ap).sum())
            sbb = float((wcur * bw * bw).sum())
            sba = float((wcur * bw * Ap).sum())
            det = sw * sbb - sb * sb
            if det > 1e-18 * (abs(sw * sbb) + abs(sb * sb) + 1e-30):
                g = float(np.clip((sw * sba - sb * sa) / det, 0.35, 2.8))
            h = float(np.clip((sa - g * sb) / sw, -2.0, 2.0))
            r = g * bw + h - Ap
            if rr == 0:
                med = float(np.median(r))
                sc = max(1.4826 * float(np.median(np.abs(r - med))), 1e-4)
                wcur = w0 / (1.0 + (r / (3.0 * sc)) ** 2)

        sw = float(wcur.sum()) + 1e-12
        sb = float((wcur * bw).sum())
        sa = float((wcur * Ap).sum())
        sbb = float((wcur * bw * bw).sum())
        sba = float((wcur * bw * Ap).sum())
        det = sw * sbb - sb * sb
        if det > 1e-18 * (abs(sw * sbb) + abs(sb * sb) + 1e-30):
            g = float(np.clip((sw * sba - sb * sa) / det, 0.35, 2.8))
        h = float(np.clip((sa - g * sb) / sw, -2.0, 2.0))
        r = g * bw + h - Ap

        J = np.column_stack([(g * gx).ravel(), (g * gy).ravel()])
        wv = wcur.ravel()
        H = J.T @ (J * wv[:, None])
        rhs = J.T @ (wv * r.ravel())
        tr = max(float(np.mean(np.diag(H))), 1e-8)
        H += np.eye(2) * (1e-4 * tr + 1e-12)
        try:
            dp = -np.linalg.solve(H, rhs)
        except Exception:
            break
        if not np.all(np.isfinite(dp)):
            break
        du = float(np.clip(dp[0], -0.28, 0.28))
        dv = float(np.clip(dp[1], -0.28, 0.28))
        ru = float(np.clip(ru + du, -0.48, 0.48))
        rv = float(np.clip(rv + dv, -0.48, 0.48))
        if abs(du) + abs(dv) < 1e-3:
            break
    return ru, rv


def _local_field_zncc(a, bspl, p, basis, Y, X, w0, ru, rv):
    U = np.zeros(Y.shape, float)
    V = np.zeros(Y.shape, float)
    for k in range(10):
        U += p[k] * basis[..., k]
        V += p[10 + k] * basis[..., k]
    bw = nd.map_coordinates(bspl, [Y + V + rv, X + U + ru],
                            order=3, prefilter=False, mode='nearest')
    lo_y, lo_x = int(Y[0, 0]), int(X[0, 0])
    Ap = a[lo_y:lo_y + Y.shape[0], lo_x:lo_x + X.shape[1]]
    ws = float(w0.sum()) + 1e-12
    a0 = Ap - float((w0 * Ap).sum() / ws)
    b0 = bw - float((w0 * bw).sum() / ws)
    sa = float((w0 * a0 * a0).sum()) + 1e-20
    sb = float((w0 * b0 * b0).sum()) + 1e-20
    return float((w0 * a0 * b0).sum() / np.sqrt(sa * sb + 1e-30))


def estimate(A, B, G):
    try:
        A = np.asarray(A, float)
        B = np.asarray(B, float)
        G = np.asarray(G, float)
        n = A.shape[0]
        cx = cy = (n - 1) / 2.0

        a = _preprocess(A, G)
        b = _preprocess(B, G)
        a = a - nd.gaussian_filter(a, 7.0)
        b = b - nd.gaussian_filter(b, 7.0)
        a = nd.gaussian_filter(a, 0.50)
        b = nd.gaussian_filter(b, 0.50)

        bspl0 = nd.spline_filter(b, order=3, mode='nearest')
        a1 = nd.gaussian_filter(a, 0.8)
        b1 = nd.gaussian_filter(b, 0.8)
        bspl1 = nd.spline_filter(b1, order=3, mode='nearest')

        cands = [(float(c[0]), float(c[1])) for c in _phase_candidates(a, b)]
        for w in (16, 24, 36):
            try:
                q = _direct_local(a, b, w)
                if q is not None:
                    cands.append((float(q[0]), float(q[1])))
            except Exception:
                pass
        if not cands:
            cands = [(0.0, 0.0)]

        lo_c, hi_c = 40, 88
        Yc, Xc = np.mgrid[lo_c:hi_c, lo_c:hi_c].astype(float)
        Ac = a[lo_c:hi_c, lo_c:hi_c]
        wc = np.exp(-(((Xc - cx) ** 2 + (Yc - cy) ** 2) / (2.0 * 8.0 * 8.0)))
        ws = float(wc.sum()) + 1e-12
        Ac0 = Ac - float((wc * Ac).sum() / ws)
        wa = wc * Ac0
        sa = float((wc * Ac0 * Ac0).sum()) + 1e-20

        def score(u, v):
            try:
                bw = nd.map_coordinates(bspl0, [Yc + v, Xc + u],
                                        order=3, prefilter=False, mode='nearest')
            except Exception:
                return -1.0
            b0 = bw - float((wc * bw).sum() / ws)
            sb = float((wc * b0 * b0).sum()) + 1e-20
            z = float((wa * b0).sum() / np.sqrt(sa * sb + 1e-30))
            return z if np.isfinite(z) else -1.0

        scored = []
        for u, v in cands:
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            u = float(np.clip(u, -11.0, 11.0))
            v = float(np.clip(v, -11.0, 11.0))
            scored.append((score(u, v), u, v))
        if not scored:
            return 0.0, 0.0
        scored.sort(key=lambda t: t[0], reverse=True)
        init_z, init_u, init_v = scored[0]

        seeds = [(init_u, init_v)]
        if len(scored) > 1:
            z1, u1, v1 = scored[0]
            z2, u2, v2 = scored[1]
            if (abs(u1 - u2) + abs(v1 - v2) > 0.7 and
                    (z1 < 0.24 or z2 > z1 - 0.05)):
                seeds.append((u2, v2))

        lo, hi = 36, 92
        Y, X = np.mgrid[lo:hi, lo:hi].astype(float)
        basis = _basis10(X, Y, cx, cy)
        aa0 = a[lo:hi, lo:hi]
        aa1 = a1[lo:hi, lo:hi]
        R2 = (X - cx) ** 2 + (Y - cy) ** 2
        weights = [np.exp(-R2 / (2.0 * s * s))
                   for s in (15.0, 12.5, 10.5, 9.0, 7.0)]

        best_z = init_z
        best_u, best_v = init_u, init_v
        best_p = np.zeros(20, float)
        best_p[0], best_p[10] = init_u, init_v

        for seed in seeds:
            try:
                recs = _gn_refine(seed, Y, X, basis, aa0, aa1,
                                  bspl0, bspl1, weights, n)
            except Exception:
                recs = []
            for p in recs:
                if not np.all(np.isfinite(p)):
                    continue
                u, v = _field_mean(p)
                if abs(u) > 11.2 or abs(v) > 11.2:
                    continue
                z = score(u, v)
                if np.isfinite(z) and z > best_z:
                    best_z, best_u, best_v, best_p = z, u, v, p.copy()

        if best_z < init_z + 0.0004:
            best_u, best_v = init_u, init_v
            best_p = np.zeros(20, float)
            best_p[0], best_p[10] = init_u, init_v
            best_z = init_z

        # Small residual translation after applying the fitted field locally.
        try:
            lr0, lr1 = 48, 80
            Yr, Xr = np.mgrid[lr0:lr1, lr0:lr1].astype(float)
            basis_r = _basis10(Xr, Yr, cx, cy)
            w0r = np.exp(-(((Xr - cx) ** 2 + (Yr - cy) ** 2) / (2.0 * 6.0 * 6.0)))
            ru, rv = _residual_translate(a, bspl0, best_p, basis_r, Yr, Xr, w0r)
            if np.isfinite(ru) and np.isfinite(rv):
                z0 = _local_field_zncc(a, bspl0, best_p, basis_r, Yr, Xr, w0r, 0.0, 0.0)
                z1 = _local_field_zncc(a, bspl0, best_p, basis_r, Yr, Xr, w0r, ru, rv)
                if z1 > z0 + 0.0002 and (abs(ru) + abs(rv)) < 0.9:
                    su = float(best_u + 0.85 * ru)
                    sv = float(best_v + 0.85 * rv)
                    zs = score(su, sv)
                    if zs > best_z - 0.0015 or zs > best_z + 0.0001:
                        best_u, best_v = su, sv
        except Exception:
            pass

        if not (np.isfinite(best_u) and np.isfinite(best_v)):
            best_u, best_v = init_u, init_v
        return float(np.clip(best_u, -11.5, 11.5)), float(np.clip(best_v, -11.5, 11.5))
    except Exception:
        return 0.0, 0.0
