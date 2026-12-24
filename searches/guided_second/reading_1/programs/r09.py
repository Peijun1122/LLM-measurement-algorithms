import numpy as np
from scipy import ndimage as nd

_FULL = 128
_N = 64
_K = (_FULL - _N) // 2
_C = (_N - 1) / 2.0


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= float(np.median(D))
    # Particle band-pass: keep 2-3 px particles, suppress residual lighting.
    S = (nd.gaussian_filter(D, 0.60, mode="nearest")
         - nd.gaussian_filter(D, 3.20, mode="nearest"))
    S -= float(np.median(S))
    return S


def _peaks(SA, SB, X, Y, sigw, maxn=5):
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    sw = np.exp(-r2 / (4.0 * sigw * sigw))
    a = SA * sw
    b = SB * sw
    a = a - a.mean()
    b = b - b.mean()

    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    c = _N // 2
    R = 10
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    mx = nd.maximum_filter(sub, size=3, mode="nearest")
    iy, ix = np.nonzero(sub == mx)
    if len(iy) == 0:
        return [(0.0, 0.0)]

    vals = sub[iy, ix]
    order = np.argsort(vals)[::-1]
    out = []
    for k in order:
        y = int(iy[k])
        x = int(ix[k])
        if y <= 0 or y >= 2 * R or x <= 0 or x >= 2 * R:
            continue
        gy = c - R + y
        gx = c - R + x
        sx = _p3(C[gy, gx - 1], C[gy, gx], C[gy, gx + 1])
        sy = _p3(C[gy - 1, gx], C[gy, gx], C[gy + 1, gx])
        out.append((float(x - R + sx), float(y - R + sy)))
        if len(out) >= maxn:
            break
    if not out:
        out.append((0.0, 0.0))
    return out


def _ncc(SAf, SBf, u, v, X, Y, sigw):
    xa = X - 0.5 * u
    ya = Y - 0.5 * v
    xb = X + 0.5 * u
    yb = Y + 0.5 * v

    valid = (
        (xa >= 1.0) & (xa <= _N - 2.0) &
        (ya >= 1.0) & (ya <= _N - 2.0) &
        (xb >= 1.0) & (xb <= _N - 2.0) &
        (yb >= 1.0) & (yb <= _N - 2.0)
    )
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    w = np.exp(-r2 / (2.0 * sigw * sigw)) * valid.astype(float)
    ws = float(w.sum())
    if ws < 1e-9:
        return -2.0

    wa = nd.map_coordinates(
        SAf, [ya, xa], order=3, mode="nearest", prefilter=False
    )
    wb = nd.map_coordinates(
        SBf, [yb, xb], order=3, mode="nearest", prefilter=False
    )

    ma = float((w * wa).sum() / ws)
    mb = float((w * wb).sum() / ws)
    da = wa - ma
    db = wb - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-14 or vb < 1e-14:
        return -2.0
    cov = float((w * da * db).sum())
    return cov / np.sqrt(va * vb + 1e-18)


def _dense_stage(SA, SB, U, V, blur, sigw, post,
                 nit, alpha, amp_floor, robk, step, X, Y):
    if blur > 0.0:
        a = nd.gaussian_filter(SA, blur, mode="nearest")
        b = nd.gaussian_filter(SB, blur, mode="nearest")
    else:
        a = SA
        b = SB

    SAf = nd.spline_filter(a, order=3, mode="nearest")
    SBf = nd.spline_filter(b, order=3, mode="nearest")

    for it in range(nit):
        xa = X - 0.5 * U
        ya = Y - 0.5 * V
        xb = X + 0.5 * U
        yb = Y + 0.5 * V

        wa = nd.map_coordinates(
            SAf, [ya, xa], order=3, mode="nearest", prefilter=False
        )
        wb = nd.map_coordinates(
            SBf, [yb, xb], order=3, mode="nearest", prefilter=False
        )

        valid = (
            (xa >= 1.0) & (xa <= _N - 2.0) &
            (ya >= 1.0) & (ya <= _N - 2.0) &
            (xb >= 1.0) & (xb <= _N - 2.0) &
            (yb >= 1.0) & (yb <= _N - 2.0)
        )
        if int(valid.sum()) < 200:
            break

        res = wb - wa
        med = float(np.median(res[valid]))
        res = res - med

        amp_arr = 0.5 * (np.abs(wa[valid]) + np.abs(wb[valid]))
        amp = float(np.percentile(amp_arr, 95.0))
        if not np.isfinite(amp) or amp < 1e-8:
            break

        rr = res[valid]
        rr_med = float(np.median(rr))
        mad = 1.4826 * float(np.median(np.abs(rr - rr_med)))
        sc = max(mad, amp_floor * amp, 1e-7)

        wr = 1.0 / (1.0 + (res / (robk * sc)) ** 2)
        wv = valid.astype(float) * wr

        gya, gxa = np.gradient(wa)
        gyb, gxb = np.gradient(wb)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        Hxx = nd.gaussian_filter(wv * gx * gx, sigw,
                                 mode="nearest", truncate=2.5)
        Hxy = nd.gaussian_filter(wv * gx * gy, sigw,
                                 mode="nearest", truncate=2.5)
        Hyy = nd.gaussian_filter(wv * gy * gy, sigw,
                                 mode="nearest", truncate=2.5)
        bx = nd.gaussian_filter(wv * gx * res, sigw,
                                mode="nearest", truncate=2.5)
        by = nd.gaussian_filter(wv * gy * res, sigw,
                                mode="nearest", truncate=2.5)

        tr = Hxx + Hyy
        tiny = (0.03 * amp) ** 2 + 1e-14
        lam = alpha * tr + tiny
        Axx = Hxx + lam
        Ayy = Hyy + lam
        det = Axx * Ayy - Hxy * Hxy
        good = det > (1e-12 * (Axx + Ayy) ** 2 + 1e-18)

        dx = np.zeros_like(U)
        dy = np.zeros_like(V)
        dx[good] = -((Ayy[good] * bx[good] - Hxy[good] * by[good])
                     / det[good])
        dy[good] = -((Axx[good] * by[good] - Hxy[good] * bx[good])
                     / det[good])

        conf = tr / (tr + (0.055 * amp) ** 2 + 1e-14)
        dx *= conf
        dy *= conf

        dx = np.clip(dx, -0.90, 0.90)
        dy = np.clip(dy, -0.90, 0.90)
        dx = nd.gaussian_filter(dx, post, mode="nearest", truncate=2.0)
        dy = nd.gaussian_filter(dy, post, mode="nearest", truncate=2.0)

        U = U + step * dx
        V = V + step * dy
        U = np.clip(U, -10.0, 10.0)
        V = np.clip(V, -10.0, 10.0)

        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
            break

        duc = float(np.mean(step * dx[27:37, 27:37]))
        dvc = float(np.mean(step * dy[27:37, 27:37]))
        if it >= 1 and abs(duc) + abs(dvc) < 1.2e-3:
            break

    return U, V


def estimate(A, B, G):
    A = np.asarray(A, float)[_K:_K + _N, _K:_K + _N]
    B = np.asarray(B, float)[_K:_K + _N, _K:_K + _N]
    G = np.asarray(G, float)[_K:_K + _N, _K:_K + _N]

    SA = _prep(A, G)
    SB = _prep(B, G)

    Y, X = np.mgrid[:_N, :_N].astype(float)

    # Collect correlation hypotheses from local, medium and wide windows.
    cands = []
    for sig in (9.0, 16.0, 24.0):
        for u, v in _peaks(SA, SB, X, Y, sig, maxn=5):
            ok = True
            for uu, vv in cands:
                if (u - uu) ** 2 + (v - vv) ** 2 < 1.5 ** 2:
                    ok = False
                    break
            if ok:
                cands.append((u, v))
    if not cands:
        cands = [(0.0, 0.0)]

    SAf = nd.spline_filter(SA, order=3, mode="nearest")
    SBf = nd.spline_filter(SB, order=3, mode="nearest")

    best = cands[0]
    best_score = -1e9
    for u, v in cands:
        s1 = _ncc(SAf, SBf, u, v, X, Y, 7.5)
        s2 = _ncc(SAf, SBf, u, v, X, Y, 11.5)
        score = 0.58 * s1 + 0.42 * s2
        if score > best_score:
            best_score = score
            best = (u, v)

    u0, v0 = best
    U = np.full((_N, _N), float(u0), float)
    V = np.full((_N, _N), float(v0), float)

    # Direct symmetric dense registration: no global affine model.
    # (blur, tensor_sigma, post_sigma, iterations,
    #  regularization, amplitude floor, robust scale, step)
    schedule = (
        (2.40, 9.0, 1.30, 4, 0.045, 0.25, 8.0, 0.75),
        (1.25, 8.0, 1.10, 4, 0.038, 0.16, 5.0, 0.78),
        (0.55, 7.0, 0.90, 4, 0.032, 0.10, 3.5, 0.80),
        (0.00, 6.2, 0.80, 5, 0.026, 0.07, 2.8, 0.82),
    )
    for blur, sigw, post, nit, alpha, afloor, robk, step in schedule:
        U, V = _dense_stage(
            SA, SB, U, V, blur, sigw, post, nit,
            alpha, afloor, robk, step, X, Y
        )

    u = float(np.mean(U[27:37, 27:37]))
    v = float(np.mean(V[27:37, 27:37]))
    return u, v
