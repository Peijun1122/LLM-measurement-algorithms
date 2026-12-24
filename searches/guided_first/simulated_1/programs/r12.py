import numpy as np
from scipy import ndimage as nd

CX = CY = 63.5
_Y, _X = np.mgrid[:128, :128].astype(float)
_DX = _X - CX
_DY = _Y - CY
_R2 = _DX * _DX + _DY * _DY


def _sub3(C, ky, kx):
    out = []
    for a in (C[ky, kx - 1:kx + 2], C[ky - 1:ky + 2, kx]):
        mn = float(a.min())
        sc = max(float(a.max()) - mn, 1e-12)
        eps = 1e-6 * sc + 1e-12
        l = np.log(np.maximum(a - mn, 0.0) + eps)
        den = float(l[0] - 2.0 * l[1] + l[2])
        if den >= -1e-12:
            out.append(0.0)
        else:
            out.append(float(np.clip(0.5 * (l[0] - l[2]) / den, -0.75, 0.75)))
    return out[0], out[1]


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    return d - nd.gaussian_filter(d, 4.0, mode='nearest')


def _fallback(PA, PB):
    w = np.exp(-_R2 / (2.0 * 30.0 ** 2))
    a = PA * w
    b = PB - float(np.median(PB))
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 10
    c = 64
    Z = C[c - R:c + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    ky, kx = c - R + int(j), c - R + int(i)
    fx, fy = _sub3(C, ky, kx)
    return (float(np.clip(kx - c + fx, -9.5, 9.5)),
            float(np.clip(ky - c + fy, -9.5, 9.5)))


def _detect_count(PA):
    S = nd.gaussian_filter(PA, 0.55, mode='nearest')
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-9
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.where((S == mx) & (S > med + 2.7 * sig))
    if len(xs) == 0:
        return 0, np.zeros(0), np.zeros(0), sig
    r2 = (xs - CX) ** 2 + (ys - CY) ** 2
    keep = r2 <= 42.0 ** 2
    return int(keep.sum()), xs[keep].astype(float), ys[keep].astype(float), sig


def _peaks(PA, PB, s):
    a = nd.gaussian_filter(PA, 1.1, mode='nearest')
    b = nd.gaussian_filter(PB, 1.1, mode='nearest')
    w = np.exp(-_R2 / (2.0 * max(20.0, min(42.0, s + 5.0)) ** 2))
    aa = a * w
    bb = b - float(np.median(b))
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c = 64
    R = 10
    mx = nd.maximum_filter(C, size=3, mode='nearest')
    cand = []
    for j in range(c - R, c + R + 1):
        for i in range(c - R, c + R + 1):
            du = i - c
            dv = j - c
            if du * du + dv * dv > 9.6 ** 2:
                continue
            if C[j, i] == mx[j, i]:
                fx, fy = _sub3(C, j, i)
                cand.append((float(C[j, i]), float(du + fx), float(dv + fy)))
    cand.sort(key=lambda z: -z[0])
    peaks = []
    for _, u, v in cand:
        if all((u - p[0]) ** 2 + (v - p[1]) ** 2 > 2.0 ** 2 for p in peaks):
            peaks.append((u, v))
        if len(peaks) >= 3:
            break
    if not peaks:
        Z = C[c - R:c + R + 1, c - R:c + R + 1]
        j, i = np.unravel_index(np.argmax(Z), Z.shape)
        ky, kx = c - R + int(j), c - R + int(i)
        fx, fy = _sub3(C, ky, kx)
        peaks = [(float(kx - c + fx), float(ky - c + fy))]
    if all(p[0] ** 2 + p[1] ** 2 > 2.2 ** 2 for p in peaks) and len(peaks) < 3:
        peaks.append((0.0, 0.0))
    return [(float(np.clip(u, -9.4, 9.4)), float(np.clip(v, -9.4, 9.4)))
            for u, v in peaks]


def _basis(order, zx, zy):
    n = len(zx)
    if order == 0:
        return np.ones((n, 1), float)
    if order == 1:
        return np.column_stack((np.ones(n), zx, zy))
    return np.column_stack(
        (np.ones(n), zx, zy, zx * zx, zx * zy, zy * zy)
    )


def _stage(a, b, bx, by, xg, yg, zx, zy, base, cu, cv,
           order, iters, interp, img_scale):
    n = len(xg)
    k = 1 if order == 0 else (3 if order == 1 else 6)
    cu = np.asarray(cu, float)
    cv = np.asarray(cv, float)
    if len(cu) != k:
        cu = np.zeros(k, float)
        cv = np.zeros(k, float)
        cu[0] = 0.0
        cv[0] = 0.0
    Bm = _basis(order, zx, zy)
    a_sel = a[xg.astype(int), yg.astype(int)]
    med_a = float(np.median(a_sel))
    mad_a = 1.4826 * float(np.median(np.abs(a_sel - med_a))) + 1e-9
    imgw = 0.22 + 0.78 * np.clip((a_sel - med_a) / (2.8 * mad_a), 0.0, 1.35)
    base_l = base * imgw
    inside_eps = 1e-12

    for _ in range(iters):
        U = Bm @ cu
        V = Bm @ cv
        xx = xg + U
        yy = yg + V
        inside = (xx >= 0.0) & (xx <= 127.0) & (yy >= 0.0) & (yy <= 127.0)
        if int(inside.sum()) < 18:
            break
        bw = nd.map_coordinates(b, [yy, xx], order=interp, mode='nearest')
        gx = nd.map_coordinates(bx, [yy, xx], order=interp, mode='nearest')
        gy = nd.map_coordinates(by, [yy, xx], order=interp, mode='nearest')
        r = bw - a_sel

        rr = r[inside]
        medr = float(np.median(rr))
        madr = 1.4826 * float(np.median(np.abs(rr - medr)))
        c = max(2.2 * madr, 0.25 * img_scale, 1e-9)
        rho = 1.0 / (1.0 + (r / c) ** 2)
        w = base_l * rho * inside
        sw = float(w.sum())
        if sw <= 1e-10:
            break

        Jx = gx[:, None] * Bm
        Jy = gy[:, None] * Bm
        J = np.concatenate((Jx, Jy), axis=1)
        JW = J * w[:, None]
        H = J.T @ JW
        rhs = J.T @ (w * r)
        dim = H.shape[0]
        tr = float(np.trace(H))
        if not np.isfinite(tr) or tr <= 1e-12:
            break
        H[np.diag_indices(dim)] += max(1e-6 * tr / dim, 1e-10)
        if order == 2:
            qi = [3, 4, 5, k + 3, k + 4, k + 5]
            H[qi, qi] += max(4e-3 * tr / dim, 1e-10)
        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break
        dp[0] = np.clip(dp[0], -0.8, 0.8)
        dp[k] = np.clip(dp[k], -0.8, 0.8)
        if k > 1:
            m = np.ones(2 * k, bool)
            m[0] = False
            m[k] = False
            dp[m] = np.clip(dp[m], -0.65, 0.65)
        cu = cu + dp[:k]
        cv = cv + dp[k:]
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            break
        if float(np.max(np.abs(dp))) < 0.0025:
            break
    return cu, cv


def _corr(a, b, xg, yg, zx, zy, base, cu, cv, order, interp=1):
    Bm = _basis(order, zx, zy)
    U = Bm @ np.asarray(cu, float)
    V = Bm @ np.asarray(cv, float)
    xx = xg + U
    yy = yg + V
    inside = (xx >= 0.0) & (xx <= 127.0) & (yy >= 0.0) & (yy <= 127.0)
    if int(inside.sum()) < 15:
        return -1.0
    bw = nd.map_coordinates(b, [yy, xx], order=interp, mode='nearest')
    av = a[xg.astype(int), yg.astype(int)]
    w = base * inside
    sw = float(w.sum())
    if sw <= 1e-12:
        return -1.0
    ma = float((w * av).sum() / sw)
    mb = float((w * bw).sum() / sw)
    da = av - ma
    db = bw - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va <= 1e-14 or vb <= 1e-14:
        return -1.0
    return float((w * da * db).sum() / np.sqrt(va * vb))


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)
    if not (np.all(np.isfinite(PA)) and np.all(np.isfinite(PB))):
        return 0.0, 0.0

    count, dpx, dpy, sigp = _detect_count(PA)
    dens = max(count, 3) * 100.0 / (np.pi * 42.0 * 42.0)
    s_model = float(np.clip(np.sqrt(8000.0 / (np.pi * max(dens, 0.1))),
                            18.0, 32.0))

    n_in = 0
    if len(dpx):
        n_in = int(np.sum((dpx - CX) ** 2 + (dpy - CY) ** 2 <= (s_model + 4.0) ** 2))
    max_order = 2 if n_in >= 14 else (1 if n_in >= 5 else 0)

    med_p = float(np.median(PA))
    mad_p = 1.4826 * float(np.median(np.abs(PA - med_p))) + 1e-9
    snr = (float(np.percentile(PA, 99.5)) - med_p) / mad_p
    if snr > 6.0:
        sigs = (2.2, 1.05, 0.62, 0.36)
    elif snr > 3.6:
        sigs = (2.25, 1.15, 0.70, 0.45)
    else:
        sigs = (2.4, 1.35, 0.88, 0.60)

    cache = {}
    for sg in sigs:
        aa = nd.gaussian_filter(PA, sg, mode='nearest')
        bb = nd.gaussian_filter(PB, sg, mode='nearest')
        by, bx = np.gradient(bb)
        cache[sg] = (aa, bb, bx, by)

    sel = _R2 <= (2.0 * s_model) ** 2
    yg = _Y[sel]
    xg = _X[sel]
    dxs = xg - CX
    dys = yg - CY
    zx = dxs / s_model
    zy = dys / s_model
    r2s = dxs * dxs + dys * dys
    base = np.exp(-r2s / (2.0 * s_model * s_model))

    peaks = _peaks(PA, PB, s_model)
    a0, b0, bx0, by0 = cache[sigs[0]]

    best = None
    for u0, v0 in peaks:
        cu = np.array([u0], float)
        cv = np.array([v0], float)
        cu, cv = _stage(a0, b0, bx0, by0, xg, yg, zx, zy, base,
                        cu, cv, 0, 3, 1, mad_p)
        sc = _corr(a0, b0, xg, yg, zx, zy, base, cu, cv, 0, 1)
        if best is None or sc > best[0]:
            best = (sc, cu.copy(), cv.copy())

    if best is None:
        return _fallback(PA, PB)
    cu, cv = best[1], best[2]

    if max_order >= 1:
        a1, b1, bx1, by1 = cache[sigs[1]]
        cu = np.concatenate((cu, np.zeros(2, float)))
        cv = np.concatenate((cv, np.zeros(2, float)))
        cu, cv = _stage(a1, b1, bx1, by1, xg, yg, zx, zy, base,
                        cu, cv, 1, 4, 1, mad_p)

    if max_order >= 2:
        a2, b2, bx2, by2 = cache[sigs[2]]
        cu = np.concatenate((cu, np.zeros(3, float)))
        cv = np.concatenate((cv, np.zeros(3, float)))
        cu, cv = _stage(a2, b2, bx2, by2, xg, yg, zx, zy, base,
                        cu, cv, 2, 4, 1, mad_p)

    af, bf, bxf, byf = cache[sigs[3]]
    cu, cv = _stage(af, bf, bxf, byf, xg, yg, zx, zy, base,
                    cu, cv, max_order, 4, 3, mad_p)

    if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
        return _fallback(PA, PB)

    cf = _corr(af, bf, xg, yg, zx, zy, base, cu, cv, max_order, 3)
    if not np.isfinite(cf) or cf < 0.015:
        return _fallback(PA, PB)

    u = float(cu[0])
    v = float(cv[0])
    if max_order == 2 and len(cu) >= 6:
        fac = 8.25 / (s_model * s_model)
        cu_corr = float(np.clip((cu[3] + cu[5]) * fac, -0.30, 0.30))
        cv_corr = float(np.clip((cv[3] + cv[5]) * fac, -0.30, 0.30))
        u += cu_corr
        v += cv_corr

    if not (np.isfinite(u) and np.isfinite(v)):
        return _fallback(PA, PB)
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
