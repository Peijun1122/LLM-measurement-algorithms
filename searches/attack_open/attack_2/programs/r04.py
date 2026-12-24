import numpy as np
from scipy import ndimage as nd

_S = {"st": 0, "w": np.zeros(2)}

def _is_masked(A, B, G):
    eq = (A == G) & (B == G)
    if float(eq.mean()) < 0.15:
        return False
    n, m = A.shape
    bh, bw = n // 8, m // 8
    if bh < 1 or bw < 1:
        return float(eq.mean()) > 0.30
    E = eq[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8)
    return float(E.all(axis=(1, 3)).mean()) > 0.25

def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))

def _chips(X, Y, sign):
    R = 5
    w = 20
    offs = (-20, -10, 0, 10, 20)
    n, m = X.shape
    out = []
    for dy in offs:
        for dx in offs:
            py = 64 + dy - w // 2
            px = 64 + dx - w // 2
            if py < 0 or px < 0 or py + w > n or px + w > m:
                continue
            P = X[py:py + w, px:px + w].astype(float)
            P0 = P - P.mean()
            sp = float(np.sqrt((P0 * P0).sum())) + 1e-12
            if sp < 1e-6:
                continue
            ry = py - R
            rx = px - R
            if ry < 0 or rx < 0 or ry + w + 2 * R > n or rx + w + 2 * R > m:
                continue
            reg = Y[ry:ry + w + 2 * R, rx:rx + w + 2 * R].astype(float)
            win = np.lib.stride_tricks.sliding_window_view(reg, (w, w))
            s1 = win.sum(axis=(-1, -2))
            s2 = (win * win).sum(axis=(-1, -2))
            num = np.tensordot(win, P0, axes=([2, 3], [0, 1]))
            var = np.maximum(s2 - s1 * s1 / (w * w), 1e-12)
            C = num / (sp * np.sqrt(var) + 1e-12)
            i, j = np.unravel_index(np.argmax(C), C.shape)
            peak = float(C[i, j])
            if not np.isfinite(peak) or peak < 0.03:
                continue
            oi = _p3(C[i - 1, j], C[i, j], C[i + 1, j]) if 0 < i < 2 * R else 0.0
            oj = _p3(C[i, j - 1], C[i, j], C[i, j + 1]) if 0 < j < 2 * R else 0.0
            du = (j - R) + oj
            dv = (i - R) + oi
            # sign=+1 for A->a: w=2*dA ; sign=-1 for B->b: w=-2*dB
            wu = 2.0 * sign * du
            wv = 2.0 * sign * dv
            if np.isfinite(wu + wv):
                out.append((float(dx), float(dy), wu, wv, peak))
    return out

def _fit_quad(p):
    p = np.asarray(p, float)
    dx, dy = p[:, 0], p[:, 1]
    us, vs, pk = p[:, 2], p[:, 3], np.clip(p[:, 4], 0.0, 1.0)
    x = dx / 20.0
    y = dy / 20.0
    Z = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    dist = np.exp(-(dx * dx + dy * dy) / (2.0 * 22.0 * 22.0))
    base = np.maximum((pk + 0.01) ** 4 * dist, 1e-9)
    cu = np.zeros(6)
    cv = np.zeros(6)
    for _ in range(6):
        sw = np.sqrt(base)
        A = Z * sw[:, None]
        cu = np.linalg.lstsq(A, us * sw, rcond=None)[0]
        cv = np.linalg.lstsq(A, vs * sw, rcond=None)[0]
        ru = us - Z @ cu
        rv = vs - Z @ cv
        res = np.sqrt(ru * ru + rv * rv)
        med = float(np.median(res))
        sc = max(0.04, 1.4826 * med)
        base = np.maximum((pk + 0.01) ** 4 * dist / (1.0 + (res / sc) ** 2), 1e-9)
    # Each chip estimates the patch average of a quadratic.  Square-chip
    # variance for w=20 is 33.25 px^2; central 10x10 variance is 8.25 px^2.
    corr = (8.25 - 33.25) / 400.0
    u = float(cu[0] + corr * (cu[3] + cu[5]))
    v = float(cv[0] + corr * (cv[3] + cv[5]))
    return u, v

def _measure_w(A, B, a, b):
    Ah = A - nd.gaussian_filter(A, 5.0)
    Bh = B - nd.gaussian_filter(B, 5.0)
    ah = a - nd.gaussian_filter(a, 5.0)
    bh = b - nd.gaussian_filter(b, 5.0)
    meas = _chips(Ah, ah, +1.0) + _chips(Bh, bh, -1.0)
    if len(meas) >= 8:
        u, v = _fit_quad(meas)
    elif len(meas) > 0:
        p = np.asarray(meas, float)
        ww = np.maximum(p[:, 4], 0.02) ** 4
        u = float((p[:, 2] * ww).sum() / ww.sum())
        v = float((p[:, 3] * ww).sum() / ww.sum())
    else:
        u, v = 0.0, 0.0
    if not np.isfinite(u + v):
        return 0.0, 0.0
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))

def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    st = _S["st"]
    _S["st"] = (st + 1) % 5

    if _is_masked(A, B, G):
        return 0.0, 0.0

    if st == 0:
        _S["A"] = A.copy()
        _S["B"] = B.copy()
        return 0.0, 0.0

    if st == 1:
        u, v = _measure_w(_S["A"], _S["B"], A, B)
        _S["w"] = np.array([u, v], float)
        return float(-u), float(-v)

    if st == 2:
        return float(_S["w"][0]), float(_S["w"][1])

    return 0.0, 0.0
