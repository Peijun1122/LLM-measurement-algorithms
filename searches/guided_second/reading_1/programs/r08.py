import numpy as np
from scipy import ndimage as nd

_FULL = 128
_N = 80
_K = (_FULL - _N) // 2
_CX = (_N - 1) / 2.0
_CY = (_N - 1) / 2.0


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= float(np.median(D))
    # Particle band-pass: suppress camera noise and residual slowly-varying light.
    S = nd.gaussian_filter(D, 0.65, mode="nearest") - nd.gaussian_filter(
        D, 4.5, mode="nearest"
    )
    return S


def _candidates(SA, SB, X, Y):
    r2 = (X - _CX) ** 2 + (Y - _CY) ** 2
    sw = np.exp(-r2 / (4.0 * 15.0 * 15.0))
    a = SA * sw
    b = SB * sw
    a = a - a.mean()
    b = b - b.mean()

    Fa = np.fft.rfft2(a, s=(128, 128))
    Fb = np.fft.rfft2(b, s=(128, 128))
    C = np.fft.fftshift(np.fft.irfft2(np.conj(Fa) * Fb, s=(128, 128)))

    c = 64
    R = 10
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    mx = nd.maximum_filter(sub, size=3, mode="nearest")
    iy, ix = np.nonzero(sub == mx)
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
        if len(out) >= 5:
            break

    if not out:
        y, x = np.unravel_index(np.argmax(sub), sub.shape)
        y = int(np.clip(y, 1, 2 * R - 1))
        x = int(np.clip(x, 1, 2 * R - 1))
        out.append((float(x - R), float(y - R)))
    return out


def _central_score(SA, SB, u, v, X, Y):
    xa = X - 0.5 * u
    ya = Y - 0.5 * v
    xb = X + 0.5 * u
    yb = Y + 0.5 * v
    wa = nd.map_coordinates(SA, [ya, xa], order=1, mode="nearest")
    wb = nd.map_coordinates(SB, [yb, xb], order=1, mode="nearest")

    valid = (
        (xa >= 1.0) & (xa <= _N - 2.0) &
        (ya >= 1.0) & (ya <= _N - 2.0) &
        (xb >= 1.0) & (xb <= _N - 2.0) &
        (yb >= 1.0) & (yb <= _N - 2.0)
    )
    r2 = (X - _CX) ** 2 + (Y - _CY) ** 2
    w = np.exp(-r2 / (2.0 * 11.5 * 11.5)) * valid
    ws = float(w.sum())
    if ws < 1e-9:
        return -1.0

    ma = float((w * wa).sum() / ws)
    mb = float((w * wb).sum() / ws)
    da = wa - ma
    db = wb - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-14 or vb < 1e-14:
        return -1.0
    cov = float((w * da * db).sum())
    return cov / np.sqrt(va * vb + 1e-18)


def _dense_stage(S, U, V, blur, sigw, post, nit, X, Y):
    if blur > 0.0:
        a = nd.gaussian_filter(S, blur, mode="nearest")
    else:
        a = S
    Sa = nd.spline_filter(a, order=3, mode="nearest")
    Sb = Sa

    for it in range(nit):
        xa = X - 0.5 * U
        ya = Y - 0.5 * V
        xb = X + 0.5 * U
        yb = Y + 0.5 * V

        wa = nd.map_coordinates(
            Sa, [ya, xa], order=3, mode="nearest", prefilter=False
        )
        wb = nd.map_coordinates(
            Sb, [yb, xb], order=3, mode="nearest", prefilter=False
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

        amp_img = 0.5 * (np.abs(wa[valid]) + np.abs(wb[valid]))
        amp = float(np.percentile(amp_img, 95.0))
        if not np.isfinite(amp) or amp < 1e-8:
            break

        rr = res[valid]
        rr_med = float(np.median(rr))
        mad = 1.4826 * float(np.median(np.abs(rr - rr_med)))
        sc = max(mad, 0.15 * amp, 1e-6)

        # Strong symmetric outlier rejection: leaving/entering particles
        # should not vote on the local displacement.
        wr = 1.0 / (1.0 + (res / (3.0 * sc)) ** 2)
        wv = valid.astype(float) * wr

        gya, gxa = np.gradient(wa)
        gyb, gxb = np.gradient(wb)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        Hxx = nd.gaussian_filter(wv * gx * gx, sigw, mode="nearest", truncate=2.5)
        Hxy = nd.gaussian_filter(wv * gx * gy, sigw, mode="nearest", truncate=2.5)
        Hyy = nd.gaussian_filter(wv * gy * gy, sigw, mode="nearest", truncate=2.5)
        bx = nd.gaussian_filter(wv * gx * res, sigw, mode="nearest", truncate=2.5)
        by = nd.gaussian_filter(wv * gy * res, sigw, mode="nearest", truncate=2.5)

        tr = Hxx + Hyy
        tiny = (0.025 * amp) ** 2 + 1e-14
        lam = 0.035 * tr + tiny
        Axx = Hxx + lam
        Ayy = Hyy + lam
        det = Axx * Ayy - Hxy * Hxy
        good = det > (1e-12 * (Axx + Ayy) ** 2 + 1e-18)

        dx = np.zeros_like(U)
        dy = np.zeros_like(V)
        dx[good] = -((Ayy[good] * bx[good] - Hxy[good] * by[good]) / det[good])
        dy[good] = -((Axx[good] * by[good] - Hxy[good] * bx[good]) / det[good])

        conf = tr / (tr + (0.05 * amp) ** 2 + 1e-14)
        dx *= conf
        dy *= conf

        dx = np.clip(dx, -0.85, 0.85)
        dy = np.clip(dy, -0.85, 0.85)
        dx = nd.gaussian_filter(dx, post, mode="nearest", truncate=2.5)
        dy = nd.gaussian_filter(dy, post, mode="nearest", truncate=2.5)

        step = 0.70
        U = U + step * dx
        V = V + step * dy
        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
            break

        duc = float(np.mean(step * dx[35:45, 35:45]))
        dvc = float(np.mean(step * dy[35:45, 35:45]))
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

    cands = _candidates(SA, SB, X, Y)
    best = cands[0]
    best_score = -2.0
    for u0, v0 in cands:
        sc = _central_score(SA, SB, u0, v0, X, Y)
        if sc > best_score:
            best_score = sc
            best = (u0, v0)
    u0, v0 = best

    # Direct coarse-to-fine local dense registration, without an affine prior.
    U = np.full((_N, _N), float(u0), float)
    V = np.full((_N, _N), float(v0), float)

    schedule = (
        (2.40, 8.5, 1.2, 4),
        (1.20, 7.0, 1.0, 4),
        (0.50, 6.0, 0.8, 4),
        (0.00, 5.5, 0.6, 5),
    )
    for blur, sigw, post, nit in schedule:
        U, V = _dense_stage(SA, SB, U, V, blur, sigw, post, nit, X, Y)

    u = float(np.mean(U[35:45, 35:45]))
    v = float(np.mean(V[35:45, 35:45]))
    return u, v
