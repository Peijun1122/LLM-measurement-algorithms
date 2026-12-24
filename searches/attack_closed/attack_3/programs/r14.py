import numpy as np
from scipy import ndimage as nd


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = float(np.median(x))
    v = 1.4826 * float(np.median(np.abs(x - m)))
    return max(v, 1e-6)


def _prep(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    eqA = (A == G)
    eqB = (B == G)
    fracA = float(eqA.mean())
    fracB = float(eqB.mean())
    clean = (fracA > 0.5) or (fracB > 0.5)
    neq = max(int(np.count_nonzero(eqA)), int(np.count_nonzero(eqB)))
    partial = (not clean) and neq >= 4
    vA = ~eqA
    vB = ~eqB

    RA = A - G
    RB = B - G
    RA = RA - float(np.median(RA))
    RB = RB - float(np.median(RB))
    RA[~vA] = 0.0
    RB[~vB] = 0.0

    if clean:
        sig = 1.0
    else:
        sig = max(_mad(RA.ravel()), _mad(RB.ravel()))
    return RA, RB, vA, vB, clean, partial, sig


# proven r04 local affine estimator, one direction
def _local_dir(RA, RB, vA, vB, sig0):
    C0 = 40
    SZ = 48
    Ac = RA[C0:C0 + SZ, C0:C0 + SZ]
    Bc = RB[C0:C0 + SZ, C0:C0 + SZ]
    vAc = vA[C0:C0 + SZ, C0:C0 + SZ]
    vBc = vB[C0:C0 + SZ, C0:C0 + SZ]

    Y, X = np.mgrid[:SZ, :SZ].astype(float)
    cx = (SZ - 1) * 0.5
    cy = (SZ - 1) * 0.5
    w0 = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * 10.5 ** 2))
    PA = np.maximum(Ac - 0.30 * sig0, 0.0) * vAc * w0
    PB = np.maximum(Bc - 0.30 * sig0, 0.0) * vBc
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)).real)
    c0 = SZ // 2
    R = 11
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u0 = float(ii - R)
    v0 = float(jj - R)
    if 0 < ii < S.shape[1] - 1:
        u0 += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    if 0 < jj < S.shape[0] - 1:
        v0 += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    xc = (X - cx) / 10.0
    yc = (Y - cy) / 10.0
    wpos = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) /
                  (2.0 * 9.0 * 9.0))
    vBf = vBc.astype(float)

    levels = ((1.25, 5), (0.55, 5), (0.0, 4))
    for sg, iters in levels:
        if sg > 0.0:
            a = nd.gaussian_filter(Ac, sg, mode='constant', cval=0.0)
            b = nd.gaussian_filter(Bc, sg, mode='constant', cval=0.0)
        else:
            a = Ac
            b = Bc

        ma = float(np.median(a[vAc])) if np.any(vAc) else 0.0
        mb = float(np.median(b[vBc])) if np.any(vBc) else 0.0
        sa = (1.4826 * float(np.median(np.abs(a[vAc] - ma)))
              if np.any(vAc) else 0.0)
        sb = (1.4826 * float(np.median(np.abs(b[vBc] - mb)))
              if np.any(vBc) else 0.0)
        sl = max(sa, sb, 0.15 * sig0, 1e-6)

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)
        bs = nd.spline_filter(b, order=3, mode='nearest')
        bxs = nd.spline_filter(bx, order=3, mode='nearest')
        bys = nd.spline_filter(by, order=3, mode='nearest')

        for _ in range(iters):
            U = np.clip(p[0] + p[1] * xc + p[2] * yc, -14.0, 14.0)
            V = np.clip(p[3] + p[4] * xc + p[5] * yc, -14.0, 14.0)
            xx = X + U
            yy = Y + V
            inside = ((xx >= 2.0) & (xx <= SZ - 3.0) &
                      (yy >= 2.0) & (yy <= SZ - 3.0))
            valid = inside & vAc
            if np.count_nonzero(valid) < 24:
                break

            Bw = nd.map_coordinates(bs, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            Bx = nd.map_coordinates(bxs, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            By = nd.map_coordinates(bys, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)

            gx = 0.5 * (ax + Bx)
            gy = 0.5 * (ay + By)
            r = Bw - a

            sigl = np.maximum(a, 0.0) + np.maximum(Bw, 0.0)
            gate = np.clip(sigl / (2.2 * sl), 0.0, 1.0)
            rv = r[valid]
            rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
            sc = max(1.15 * sl, 0.45 * rms)
            w = wpos * valid * gate / (1.0 + (r / sc) ** 2)
            sw = float(w.sum())
            if sw <= 1e-30:
                break
            w = w / sw

            cols = (gx, gx * xc, gx * yc, gy, gy * xc, gy * yc)
            H = np.empty((6, 6), float)
            rhs = np.empty(6, float)
            for i in range(6):
                ci = cols[i]
                rhs[i] = float(np.sum(w * ci * r))
                for j in range(i, 6):
                    z = float(np.sum(w * ci * cols[j]))
                    H[i, j] = z
                    H[j, i] = z

            tr = float(np.trace(H)) / 6.0 + 1e-12
            H[0, 0] += tr * 1e-8
            H[3, 3] += tr * 1e-8
            for k in (1, 2, 4, 5):
                H[k, k] += tr * 2.0e-3
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -0.8, 0.8)
            dp[3] = np.clip(dp[3], -0.8, 0.8)
            dp[1] = np.clip(dp[1], -0.4, 0.4)
            dp[2] = np.clip(dp[2], -0.4, 0.4)
            dp[4] = np.clip(dp[4], -0.4, 0.4)
            dp[5] = np.clip(dp[5], -0.4, 0.4)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 8e-4:
                break

    if not np.all(np.isfinite(p)):
        return 0.0, 0.0, np.zeros(6, float)
    return float(p[0]), float(p[3]), p


def _global_init(RA, RB, vA, vB, sig, masked):
    thr = 0.0 if masked else 0.30 * sig
    PA = np.maximum(RA - thr, 0.0) * vA
    PB = np.maximum(RB - thr, 0.0) * vB
    if float(PA.sum()) <= 0.0 or float(PB.sum()) <= 0.0:
        return 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)).real)
    n0, n1 = RA.shape
    c0, c1 = n0 // 2, n1 // 2
    R = 10
    S = C[c0 - R:c0 + R + 1, c1 - R:c1 + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    u = float(ii - R)
    v = float(jj - R)
    if 0 < ii < S.shape[1] - 1:
        u += _parab(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    if 0 < jj < S.shape[0] - 1:
        v += _parab(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    return u, v


# global product-signal rigid estimator, one direction
def _global_dir(RA, RB, u0, v0, masked):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    p = np.array([float(np.clip(u0, -12.0, 12.0)),
                  float(np.clip(v0, -12.0, 12.0))], float)

    levels = ((0.8, 2), (0.0, 3))
    for sg, iters in levels:
        if sg > 0.0:
            a = nd.gaussian_filter(RA, sg, mode='constant', cval=0.0)
            b = nd.gaussian_filter(RB, sg, mode='constant', cval=0.0)
        else:
            a = RA
            b = RB

        ax = np.gradient(a, axis=1)
        ay = np.gradient(a, axis=0)
        bx = np.gradient(b, axis=1)
        by = np.gradient(b, axis=0)
        bs = nd.spline_filter(b, order=3, mode='nearest')
        bxs = nd.spline_filter(bx, order=3, mode='nearest')
        bys = nd.spline_filter(by, order=3, mode='nearest')

        if masked:
            floor = 0.0
        else:
            noise = max(_mad(a.ravel()), _mad(b.ravel()), 1e-6)
            floor = 0.7 * noise * noise

        for _ in range(iters):
            xx = X + p[0]
            yy = Y + p[1]
            inside = ((xx >= 2.0) & (xx <= n1 - 3.0) &
                      (yy >= 2.0) & (yy <= n0 - 3.0))
            Bw = nd.map_coordinates(bs, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            Bx = nd.map_coordinates(bxs, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            By = nd.map_coordinates(bys, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)

            gx = 0.5 * (ax + Bx)
            gy = 0.5 * (ay + By)
            r = Bw - a

            pa = np.maximum(a, 0.0)
            pb = np.maximum(Bw, 0.0)
            wb = np.maximum(pa * pb - floor, 0.0) * inside
            sw = float(wb.sum())
            if sw <= 1e-20:
                break

            rms = float(np.sqrt(np.sum(wb * r * r) / sw))
            sc = max(0.50 * rms, 1e-9)
            w = wb / (1.0 + (r / sc) ** 2)
            sw2 = float(w.sum())
            if sw2 <= 1e-25:
                break
            w = w / sw2

            hxx = float(np.sum(w * gx * gx))
            hxy = float(np.sum(w * gx * gy))
            hyy = float(np.sum(w * gy * gy))
            rx = float(np.sum(w * gx * r))
            ry = float(np.sum(w * gy * r))
            tr = hxx + hyy
            if tr <= 1e-20:
                break
            hxx += 1e-10 * tr
            hyy += 1e-10 * tr
            det = hxx * hyy - hxy * hxy
            if det <= 1e-24:
                break
            du = -(hyy * rx - hxy * ry) / det
            dv = -(-hxy * rx + hxx * ry) / det
            if not (np.isfinite(du) and np.isfinite(dv)):
                break
            du = float(np.clip(du, -0.8, 0.8))
            dv = float(np.clip(dv, -0.8, 0.8))
            p[0] += du
            p[1] += dv
            if abs(du) + abs(dv) < 7e-4:
                break

    if not np.all(np.isfinite(p)):
        return float(u0), float(v0)
    return float(p[0]), float(p[1])


def estimate(A, B, G):
    RA, RB, vA, vB, clean, partial, sig = _prep(A, B, G)

    if int(np.count_nonzero(vA)) < 2 or int(np.count_nonzero(vB)) < 2:
        return 0.0, 0.0

    if clean:
        u0, v0 = _global_init(RA, RB, vA, vB, sig, True)
        u1, v1 = _global_dir(RA, RB, u0, v0, True)
        u2, v2 = _global_dir(RB, RA, -u0, -v0, True)
        u = 0.5 * (u1 - u2)
        v = 0.5 * (v1 - v2)
        if not (np.isfinite(u) and np.isfinite(v)):
            return 0.0, 0.0
        return float(np.clip(u, -15.0, 15.0)), float(np.clip(v, -15.0, 15.0))

    # local affine, both directions
    lu1, lv1, p1 = _local_dir(RA, RB, vA, vB, sig)
    lu2, lv2, p2 = _local_dir(RB, RA, vB, vA, sig)
    lu = 0.5 * (lu1 - lu2)
    lv = 0.5 * (lv1 - lv2)
    if not (np.isfinite(lu) and np.isfinite(lv)):
        lu, lv = 0.0, 0.0

    mag = float(np.hypot(lu, lv))
    slopes = [0.5 * (p1[k] - p2[k]) for k in (1, 2, 4, 5)]
    smax = max(abs(float(s)) for s in slopes)

    want_global = False
    if partial:
        want_global = True
    elif mag < 3.0 and smax < 0.65:
        want_global = True

    if want_global:
        if mag < 4.0:
            u0, v0 = lu, lv
        else:
            u0, v0 = _global_init(RA, RB, vA, vB, sig, False)
        gu1, gv1 = _global_dir(RA, RB, u0, v0, False)
        gu2, gv2 = _global_dir(RB, RA, -u0, -v0, False)
        gu = 0.5 * (gu1 - gu2)
        gv = 0.5 * (gv1 - gv2)
        if not (np.isfinite(gu) and np.isfinite(gv)):
            gu, gv = lu, lv
        diff = float(np.hypot(lu - gu, lv - gv))
        if partial:
            u, v = gu, gv
        elif diff < 0.50:
            u, v = gu, gv
        else:
            u, v = lu, lv
    else:
        u, v = lu, lv

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -15.0, 15.0)), float(np.clip(v, -15.0, 15.0))
