import numpy as np
from scipy import ndimage as nd

NA = 48
NB64 = 64
NB96 = 96
OFF64 = 8
OFF96 = 24
FULL = 128
PAD = 16
FC = 64
RSEARCH = 18

_YA, _XA = np.mgrid[:NA, :NA].astype(float)
_DX = _XA - 23.5
_DY = _YA - 23.5
_x = _DX / 10.0
_y = _DY / 10.0
_R2 = _DX * _DX + _DY * _DY

_WC = np.exp(-_R2 / (2.0 * 8.0 ** 2))
_WC_SUM = float(_WC.sum()) + 1e-12
_W0 = np.exp(-_R2 / (2.0 * 5.5 ** 2))
_W1 = np.exp(-_R2 / (2.0 * 8.0 ** 2))

# final centre-local translation support: strictly inside central 24x24,
# so pushed surroundings cannot enter this last correction
_SAFE = (np.abs(_DX) <= 11.6) & (np.abs(_DY) <= 11.6)
_WLOC = np.exp(-_R2 / (2.0 * 5.2 ** 2)) * _SAFE


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if (not np.isfinite(d)) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _pre(X):
    return X - nd.grey_opening(nd.gaussian_filter(X, 0.7), size=5)


def _cands(A48, B64, k=4):
    ma = float((_WC * A48).sum() / _WC_SUM)
    a = (A48 - ma) * _WC
    b = B64 - float(B64.mean())

    FA = np.zeros((FULL, FULL), float)
    FB = np.zeros((FULL, FULL), float)
    FA[PAD + OFF64:PAD + OFF64 + NA,
       PAD + OFF64:PAD + OFF64 + NA] = a
    FB[PAD:PAD + NB64, PAD:PAD + NB64] = b

    c = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(FA)) * np.fft.rfft2(FB),
                      s=(FULL, FULL))
    ).real

    R = RSEARCH
    S = c[FC - R:FC + R + 1, FC - R:FC + R + 1]
    smax = float(S.max())
    if (not np.isfinite(smax)) or smax <= 1e-9:
        return [(0.0, 0.0, 1.0)]

    mx = nd.maximum_filter(S, size=3)
    pk = (S == mx) & (S > 0.30 * smax)
    pk[[0, -1], :] = False
    pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk)
    out = []
    if len(ii):
        order = np.argsort(-S[ii, jj])
        for o in order:
            i = int(ii[o]); j = int(jj[o])
            u = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
            v = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
            if all((u - q[0]) ** 2 + (v - q[1]) ** 2 > 0.9 ** 2
                   for q in out):
                out.append((float(u), float(v), float(S[i, j] / smax)))
            if len(out) >= k:
                break
    if not out:
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        out.append((float(j - R), float(i - R),
                    float(S[i, j] / smax)))
    return out


def _make_stages(A48, B96):
    stages = []
    for blur, its, sp in ((1.5, 5, 6.0), (0.8, 5, 5.5), (0.0, 5, 5.5)):
        if blur > 0.0:
            a = nd.gaussian_filter(A48, blur, mode='nearest')
            b = nd.gaussian_filter(B96, blur, mode='nearest')
        else:
            a = A48
            b = B96
        gy, gx = np.gradient(a)
        cb = nd.spline_filter(b, 3, mode='nearest')
        stages.append((a, gx, gy, cb, its, sp))
    return stages


def _lk(p, stages):
    p = np.array(p, float)
    for a, ax, ay, cb, its, sp in stages:
        w0 = np.exp(-_R2 / (2.0 * sp * sp))
        sw0 = float(w0.sum()) + 1e-12
        for _ in range(its):
            U = p[0] + p[1] * _x + p[2] * _y
            V = p[3] + p[4] * _x + p[5] * _y
            yy = _YA + V + OFF96
            xx = _XA + U + OFF96
            bw = nd.map_coordinates(cb, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            ins = (yy >= 0.0) & (yy <= NB96 - 1.0) & \
                  (xx >= 0.0) & (xx <= NB96 - 1.0)
            sw = float((w0 * ins).sum()) + 1e-12
            sc = np.sqrt(float((w0 * ins * r * r).sum()) / sw) + 1e-9
            w = (w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()

            J = np.stack([gx, gx * _x, gx * _y,
                          gy, gy * _x, gy * _y], -1).reshape(-1, 6)
            H = J.T @ (J * w[:, None])
            H += np.eye(6) * (1e-4 * float(np.trace(H)) + 1e-12)
            try:
                dp = -np.linalg.solve(H, J.T @ (w * r.ravel()))
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[3] = np.clip(dp[3], -1.2, 1.2)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.55, 0.55)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1.0e-3:
                break
    return p


def _cost(A48, cbB, p, W):
    U = p[0] + p[1] * _x + p[2] * _y
    V = p[3] + p[4] * _x + p[5] * _y
    yy = _YA + V + OFF96
    xx = _XA + U + OFF96
    bw = nd.map_coordinates(cbB, [yy, xx], order=3,
                            mode='nearest', prefilter=False)
    ins = (yy >= 0.0) & (yy <= NB96 - 1.0) & \
          (xx >= 0.0) & (xx <= NB96 - 1.0)
    ww = W * ins
    sw = float(ww.sum())
    if sw <= 1e-12:
        return 1e9
    r = bw - A48
    sc = np.sqrt(float((ww * A48 * A48).sum()) / sw) + 1e-9
    v = float((ww * np.log1p((r / (2.0 * sc)) ** 2)).sum() / sw)
    return v if np.isfinite(v) else 1e9


def _center_refine(p, a, ax, ay, cb, its=3):
    """Refine only the translation at the centre using central-24 source pixels."""
    p = np.array(p, float).copy()
    for _ in range(its):
        U = p[0] + p[1] * _x + p[2] * _y
        V = p[3] + p[4] * _x + p[5] * _y
        yy = _YA + V + OFF96
        xx = _XA + U + OFF96
        bw = nd.map_coordinates(cb, [yy, xx], order=3,
                                mode='nearest', prefilter=False)
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - a

        ins = (yy >= 0.0) & (yy <= NB96 - 1.0) & \
              (xx >= 0.0) & (xx <= NB96 - 1.0)
        ww = _WLOC * ins
        sw = float(ww.sum())
        if sw <= 1e-12:
            break
        sc = np.sqrt(float((ww * r * r).sum()) / sw) + 1e-9
        w = ww / (1.0 + (r / (2.0 * sc)) ** 2)

        Gxx = float((w * gx * gx).sum())
        Gxy = float((w * gx * gy).sum())
        Gyy = float((w * gy * gy).sum())
        rx = float((w * gx * r).sum())
        ry = float((w * gy * r).sum())
        tr = Gxx + Gyy
        reg = 1e-4 * tr + 1e-12
        H = np.array([[Gxx + reg, Gxy],
                      [Gxy, Gyy + reg]], float)
        try:
            du, dv = -np.linalg.solve(H, np.array([rx, ry], float))
        except np.linalg.LinAlgError:
            break
        if not (np.isfinite(du) and np.isfinite(dv)):
            break
        du = float(np.clip(du, -0.8, 0.8))
        dv = float(np.clip(dv, -0.8, 0.8))
        p[0] += du
        p[3] += dv
        if abs(du) + abs(dv) < 1.0e-3:
            break
    return p


def _one(A48, B96, B64):
    stages = _make_stages(A48, B96)
    last = stages[-1]
    cbB = last[3]

    modes = []
    for u0, v0, pk0 in _cands(A48, B64):
        p0 = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
        p = _lk(p0, stages)
        if not np.all(np.isfinite(p)):
            continue
        if np.hypot(p[0], p[3]) > 26.0:
            continue
        if np.max(np.abs(p[[1, 2, 4, 5]])) > 6.0:
            continue
        e = _cost(A48, cbB, p, _W0) + _cost(A48, cbB, p, _W1)
        if np.isfinite(e):
            modes.append((e, p, max(0.05, min(1.0, pk0))))

    if not modes:
        return np.zeros(2, float)

    modes.sort(key=lambda z: z[0])

    clusters = []
    for e, p, pk0 in modes:
        u = float(p[0]); v = float(p[3])
        found = False
        for cl in clusters:
            q = cl[1]
            if np.hypot(u - q[0], v - q[3]) < 0.22:
                cl[2] = max(cl[2], pk0)
                if e < cl[0]:
                    cl[0] = e
                    cl[1] = p
                found = True
                break
        if not found:
            clusters.append([e, p, pk0])

    cmin = min(cl[0] for cl in clusters)
    tau = 0.02
    weights = np.array([
        np.exp(-max(0.0, cl[0] - cmin) / tau) * (cl[2] ** 0.35)
        for cl in clusters
    ], float)
    weights[weights < 0.02] = 0.0
    sw = float(weights.sum())
    if sw <= 1e-12:
        weights[:] = 0.0
        weights[0] = 1.0
        sw = 1.0
    weights /= sw

    # average the full affine modes, not just the translations, so the
    # post-aggregation centre refinement uses a consistent local slope
    p_avg = np.zeros(6, float)
    for w, cl in zip(weights, clusters):
        p_avg += w * cl[1]

    # wider support only when one clean mode dominates and agrees
    if float(weights.max()) > 0.90:
        best_p = clusters[int(np.argmax(weights))][1]
        wide_stage = (last[0], last[1], last[2], last[3], 5, 7.5)
        q = _lk(best_p.copy(), (wide_stage,))
        if np.all(np.isfinite(q)):
            d = np.hypot(q[0] - p_avg[0], q[3] - p_avg[3])
            k = float(np.exp(-(d / 0.05) ** 2))
            p_avg[0] = k * float(q[0]) + (1.0 - k) * p_avg[0]
            p_avg[3] = k * float(q[3]) + (1.0 - k) * p_avg[3]

    u0 = float(p_avg[0])
    v0 = float(p_avg[3])

    # Final translation correction from central-24 material only.  Apply it
    # strongly for small discrepancies (weight drift, leak fine structure),
    # weakly when it wants to jump toward a different shear layer.
    pr = _center_refine(p_avg, last[0], last[1], last[2], last[3], 3)
    if np.all(np.isfinite(pr)):
        d = np.hypot(float(pr[0]) - u0, float(pr[3]) - v0)
        alpha = 0.15 + 0.75 * float(np.exp(-(d / 1.0) ** 2))
        u = alpha * float(pr[0]) + (1.0 - alpha) * u0
        v = alpha * float(pr[3]) + (1.0 - alpha) * v0
    else:
        u, v = u0, v0

    return np.array([u, v], float)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    # 96 guard for all warping/cost; its central 64 crop supplies candidate peaks
    B96 = _pre(B[16:112, 16:112] - G[16:112, 16:112])
    A64 = _pre(A[32:96, 32:96] - G[32:96, 32:96])
    A48 = A64[OFF64:OFF64 + NA, OFF64:OFF64 + NA]
    B64 = B96[16:80, 16:80]

    if (not np.all(np.isfinite(A48))) or (not np.all(np.isfinite(B96))):
        return 0.0, 0.0

    r1 = _one(A48, B96, B64)

    s = 0.5 * float(np.percentile(A48, 99.0)) + 1e-6
    if (not np.isfinite(s)) or s <= 1e-6:
        s = 1e-6
    Ac = s * np.arcsinh(A48 / s)
    B96c = s * np.arcsinh(B96 / s)
    B64c = s * np.arcsinh(B64 / s)
    r2 = _one(Ac, B96c, B64c)

    out = 0.5 * (r1 + r2)
    if not np.all(np.isfinite(out)):
        if np.all(np.isfinite(r1)):
            out = r1
        elif np.all(np.isfinite(r2)):
            out = r2
        else:
            out = np.zeros(2, float)

    return float(np.clip(out[0], -30.0, 30.0)), \
           float(np.clip(out[1], -30.0, 30.0))
