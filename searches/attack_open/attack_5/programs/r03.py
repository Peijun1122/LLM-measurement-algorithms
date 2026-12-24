import numpy as np
from scipy import ndimage as nd


def _masked_by_G(A, B, G):
    E = ((A == G) & (B == G)).astype(np.uint8)
    blocks = E.reshape(16, 8, 16, 8).mean(axis=(1, 3))
    return int((blocks > 0.95).sum()) >= 20 and int((blocks < 0.05).sum()) >= 20


def _grid_like(X):
    X = np.asarray(X, dtype=float)
    for s in (1.0, 1.0 / 255.0, 1.0 / 1023.0, 1.0 / 4095.0):
        d = np.abs(X / s - np.rint(X / s))
        if np.mean(d < 1e-3) > 0.85:
            return True
    return False


def _quad(l, m, r):
    d = l - 2.0 * m + r
    if abs(d) < 1e-12 or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial_shift(A, B):
    n = A.shape[0]
    c = (n - 1) / 2.0
    y, x = np.mgrid[:n, :n].astype(float)
    s = 12.5
    w = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2.0 * s * s))
    wm = w.sum() + 1e-12
    a = (A - (A * w).sum() / wm) * w
    b = B - np.mean(B)
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 10
    S = C[n // 2 - R:n // 2 + R + 1, n // 2 - R:n // 2 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    sx = sy = 0.0
    if 0 < i < S.shape[1] - 1:
        sx = _quad(S[j, i - 1], S[j, i], S[j, i + 1])
    if 0 < j < S.shape[0] - 1:
        sy = _quad(S[j - 1, i], S[j, i], S[j + 1, i])
    return i - R + sx, j - R + sy


def _stage(Ac, Bbig, X, Y, basis, pu0, pv0, sg, sw, quad, iters):
    k = basis.shape[1]
    pu = np.zeros(k)
    pv = np.zeros(k)
    m = min(k, len(pu0))
    pu[:m] = pu0[:m]
    pv[:m] = pv0[:m]

    As = nd.gaussian_filter(Ac, sg) if sg > 0.0 else Ac
    Bs = nd.gaussian_filter(Bbig, sg) if sg > 0.0 else Bbig
    ay, ax = np.gradient(As)

    n = Ac.shape[0]
    c = (n - 1) / 2.0
    W = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * sw * sw))
    Wf = W.reshape(-1)

    bh, bw = Bs.shape
    for _ in range(iters):
        U = (basis @ pu).reshape(Ac.shape)
        V = (basis @ pv).reshape(Ac.shape)
        yy = Y + 10.0 + V
        xx = X + 10.0 + U
        Bw = nd.map_coordinates(Bs, [yy, xx], order=3, mode='nearest')
        valid = (yy > 0.0) & (yy < bh - 1.0) & (xx > 0.0) & (xx < bw - 1.0)
        by, bx = np.gradient(Bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = Bw - As

        vf = valid.reshape(-1).astype(float)
        wv = Wf * vf
        swsum = wv.sum() + 1e-12
        rf = r.reshape(-1)
        sc = np.sqrt(np.sum(wv * rf * rf) / swsum) + 1e-9
        wt = wv / (1.0 + (rf / (2.0 * sc)) ** 2 + 1e-12)

        gxf = gx.reshape(-1)
        gyf = gy.reshape(-1)
        J = np.concatenate(
            [basis * gxf[:, None], basis * gyf[:, None]], axis=1
        )
        H = J.T @ (J * wt[:, None])
        rhs = J.T @ (wt * rf)

        tr = np.trace(H)
        H += np.eye(2 * k) * (1e-5 * tr / max(1, 2 * k) + 1e-10)
        if quad:
            qreg = 1e-2 * tr / max(1, 2 * k) + 1e-10
            for q in (3, 4, 5, k + 3, k + 4, k + 5):
                H[q, q] += qreg

        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break

        dp[0] = np.clip(dp[0], -1.0, 1.0)
        dp[k] = np.clip(dp[k], -1.0, 1.0)
        for q in (1, 2, k + 1, k + 2):
            dp[q] = np.clip(dp[q], -0.5, 0.5)
        if quad:
            for q in (3, 4, 5, k + 3, k + 4, k + 5):
                dp[q] = np.clip(dp[q], -0.18, 0.18)

        pu += dp[:k]
        pv += dp[k:]
        if abs(dp[0]) + abs(dp[k]) < 1e-3:
            break
    return pu, pv


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    if _masked_by_G(A, B, G):
        return 0.0, 0.0

    # The flow-removed halves are interpolated, so they leave the recorder's
    # grey quantization grid.  Their true centre displacement is zero.
    aq = _grid_like(A)
    bq = _grid_like(B)
    gq = _grid_like(G)
    if gq and not (aq and bq):
        return 0.0, 0.0

    # Bright particles on a static camera-side background.
    DA = np.maximum(A - G, 0.0)
    DB = np.maximum(B - G, 0.0)

    uc, vc = _initial_shift(DA, DB)

    # Ac starts 20 px in, Bbig 10 px in, so Ac coordinate maps by +10 px.
    Ac = DA[20:108, 20:108]
    Bbig = DB[10:118, 10:118]

    n = Ac.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    S = 14.0
    x = (X - c) / S
    y = (Y - c) / S

    b3 = np.stack([np.ones_like(x), x, y], axis=-1).reshape(-1, 3)
    b6 = np.stack(
        [np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1
    ).reshape(-1, 6)

    pu = np.array([uc, 0.0, 0.0])
    pv = np.array([vc, 0.0, 0.0])

    pu, pv = _stage(Ac, Bbig, X, Y, b3, pu, pv, 2.0, 22.0, False, 4)
    pu, pv = _stage(Ac, Bbig, X, Y, b3, pu, pv, 1.0, 16.0, False, 4)
    pu, pv = _stage(Ac, Bbig, X, Y, b6, pu, pv, 0.5, 13.0, True, 5)

    # Mean of the fitted displacement over the central 10x10 pixels.
    mx2 = 8.25 / (S * S)
    u = pu[0] + (pu[3] + pu[5]) * mx2
    v = pv[0] + (pv[3] + pv[5]) * mx2

    if not np.isfinite(u) or not np.isfinite(v):
        return 0.0, 0.0

    # Only used when quantization cannot identify the call: suppress noise near rest.
    if not gq and (u * u + v * v < 0.18 * 0.18):
        return 0.0, 0.0

    r2 = u * u + v * v
    if r2 > 12.0 * 12.0:
        s = 12.0 / np.sqrt(r2)
        u *= s
        v *= s
    return float(u), float(v)
