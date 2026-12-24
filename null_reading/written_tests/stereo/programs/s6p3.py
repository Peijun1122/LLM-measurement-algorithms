import numpy as np


def _integral(A):
    I = np.zeros((A.shape[0] + 1, A.shape[1] + 1), dtype=np.float64)
    I[1:, 1:] = np.cumsum(np.cumsum(np.asarray(A, dtype=np.float64), axis=0), axis=1)
    return I


def _box(I, r, H, W):
    ys = np.arange(H)
    xs = np.arange(W)
    y0 = np.clip(ys - r, 0, H)
    y1 = np.clip(ys + r + 1, 0, H)
    x0 = np.clip(xs - r, 0, W)
    x1 = np.clip(xs + r + 1, 0, W)
    S = (I[y1[:, None], x1[None, :]] - I[y0[:, None], x1[None, :]]
         - I[y1[:, None], x0[None, :]] + I[y0[:, None], x0[None, :]])
    cnt = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return S / cnt


def _wmedian(vals, wts):
    o = np.argsort(vals)
    v = vals[o]
    w = wts[o]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return 0.0
    k = int(np.searchsorted(cw, 0.5 * cw[-1]))
    k = min(k, len(v) - 1)
    return float(v[k])


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    H, W = L.shape
    WR = R.shape[1]
    D = 61
    BIG = 255.0 * 4.0

    V = np.empty((D, H, W), dtype=np.float64)
    VR = np.empty((D, H, WR), dtype=np.float64)

    for d in range(D):
        s = 64 - d
        A = np.abs(L - R[:, s:s + W])
        I = _integral(A)
        V[d] = 0.65 * _box(I, 4, H, W) + 0.35 * _box(I, 8, H, W)

        M = np.full((H, WR), BIG, dtype=np.float64)
        M[:, s:s + W] = A
        VR[d] = _box(_integral(M), 4, H, WR)

    # ---- left map -------------------------------------------------------
    idxL = np.argmin(V, axis=0)
    yy = np.broadcast_to(np.arange(H)[:, None], (H, W))
    xx = np.broadcast_to(np.arange(W)[None, :], (H, W))
    c_m = V[np.clip(idxL - 1, 0, D - 1), yy, xx]
    c_0 = V[idxL, yy, xx]
    c_p = V[np.clip(idxL + 1, 0, D - 1), yy, xx]
    den = c_m - 2.0 * c_0 + c_p
    safe = np.abs(den) > 1e-9
    delta = np.where(safe, 0.5 * (c_m - c_p) / np.where(safe, den, 1.0), 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    delta = np.where((idxL > 0) & (idxL < D - 1), delta, 0.0)
    subL = idxL + delta

    # valley sharpness (second minimum outside a +-4 window)
    band = np.abs(np.arange(D)[:, None, None] - idxL[None, :, :]) <= 4
    V2 = np.where(band, np.inf, V)
    second = np.min(V2, axis=0)
    conf = np.where(np.isfinite(second),
                    np.clip((second - c_0) / (second + 1e-6), 0.0, 1.0), 0.0)

    # texture of the left patch
    gx = np.zeros_like(L)
    gy = np.zeros_like(L)
    gx[:, 1:-1] = L[:, 2:] - L[:, :-2]
    gy[1:-1, :] = L[2:, :] - L[:-2, :]
    gm = np.sqrt(gx * gx + gy * gy)
    tex = _box(_integral(gm), 2, H, W)
    texw = np.clip(tex / 10.0, 0.05, 1.0)

    # ---- right map and left-right consistency ---------------------------
    idxR = np.argmin(VR, axis=0)
    j = xx + 64 - idxL
    valid = (j >= 0) & (j < WR)
    jc = np.clip(j, 0, WR - 1)
    dR = idxR[yy, jc]
    consistent = valid & (np.abs(idxL - dR) <= 1)

    d2 = (yy - 32.0) ** 2 + (xx - 32.0) ** 2
    gw = np.exp(-d2 / (2.0 * 11.0 ** 2))
    base = gw * texw * (0.15 + 0.85 * conf * conf)

    w = base * consistent
    if float(w.sum()) < 1e-6:
        w = base

    if float(w.sum()) < 1e-12:
        w = gw

    vals = subL.ravel()
    wts = w.ravel()
    m = _wmedian(vals, wts)

    sel = np.abs(vals - m) <= 1.5
    if float(wts[sel].sum()) > 1e-9:
        res = float(np.sum(vals[sel] * wts[sel]) / np.sum(wts[sel]))
    else:
        res = m

    if not np.isfinite(res):
        res = 0.0
    return float(np.clip(res, 0.0, 60.0))
