import numpy as np
from scipy import ndimage as nd


def _preprocess(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    h = d - nd.gaussian_filter(d, 3.0, mode='nearest')
    s = nd.gaussian_filter(h, 0.75, mode='nearest')
    med = np.median(s)
    sig = 1.4826 * np.median(np.abs(s - med))
    amp = max(float(np.max(s) - med), 1e-9)
    thr = max(1.45 * sig, 0.01 * amp, 1e-8)
    return s, thr


def _peaks(s, thr):
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    ys, xs = np.nonzero((s == mx) & (s > thr))
    keep = (xs > 0) & (xs < s.shape[1] - 1) & (ys > 0) & (ys < s.shape[0] - 1)
    ys, xs = ys[keep], xs[keep]
    if len(ys) == 0:
        return np.zeros((0, 2)), np.zeros(0)

    c = s[ys, xs]
    lx, rx = s[ys, xs - 1], s[ys, xs + 1]
    ly, ry = s[ys - 1, xs], s[ys + 1, xs]
    denx = lx - 2.0 * c + rx
    deny = ly - 2.0 * c + ry
    okx = denx < -1e-10
    oky = deny < -1e-10
    dx = np.zeros_like(c)
    dy = np.zeros_like(c)
    dx[okx] = 0.5 * (lx[okx] - rx[okx]) / denx[okx]
    dy[oky] = 0.5 * (ly[oky] - ry[oky]) / deny[oky]
    dx = np.clip(dx, -0.5, 0.5)
    dy = np.clip(dy, -0.5, 0.5)

    pts = np.stack([xs + dx, ys + dy], axis=1)
    wt = np.sqrt(np.maximum(c - thr, 1e-12))

    if len(wt) > 1600:
        idx = np.argpartition(wt, -1600)[-1600:]
        pts, wt = pts[idx], wt[idx]
    return pts, wt


def _corr_fallback(sA, sB):
    n = sA.shape[0]
    cy = cx = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - cx) ** 2 + (Y - cy) ** 2
    w = np.exp(-r2 / (2.0 * 18.0 ** 2))
    a = (sA - np.mean(sA)) * w
    b = (sB - np.mean(sB)) * w
    C = np.fft.fftshift(
        np.real(np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)))
    )
    c = n // 2
    R = 10
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    iy, ix = j + c - R, i + c - R
    p = C[iy, ix]

    dx = dy = 0.0
    denx = C[iy, ix - 1] - 2.0 * p + C[iy, ix + 1]
    deny = C[iy - 1, ix] - 2.0 * p + C[iy + 1, ix]
    if denx < -1e-12:
        dx = 0.5 * (C[iy, ix - 1] - C[iy, ix + 1]) / denx
    if deny < -1e-12:
        dy = 0.5 * (C[iy - 1, ix] - C[iy + 1, ix]) / deny
    dx = float(np.clip(dx, -0.5, 0.5))
    dy = float(np.clip(dy, -0.5, 0.5))
    return (ix - c + dx), (iy - c + dy)


def estimate(A, B, G):
    sA, tA = _preprocess(A, G)
    sB, tB = _preprocess(B, G)
    pA, wA0 = _peaks(sA, tA)
    pB, wB0 = _peaks(sB, tB)

    if len(pA) < 4 or len(pB) < 4:
        return _corr_fallback(sA, sB)

    cx = cy = 63.5

    # A particles: central region, with a Gaussian priority toward the centre.
    da2 = (pA[:, 0] - cx) ** 2 + (pA[:, 1] - cy) ** 2
    selA = np.nonzero(da2 <= 30.0 ** 2)[0]
    if len(selA) < 3:
        selA = np.argsort(da2)[:min(30, len(da2))]
    selA = selA[np.argsort(da2[selA])[:180]]
    cw = np.exp(-da2[selA] / (2.0 * 8.5 ** 2))
    XA = pA[selA, 0]
    YA = pA[selA, 1]
    WA = wA0[selA] * cw

    # B particles: anywhere a partner of A could lie.
    db2 = (pB[:, 0] - cx) ** 2 + (pB[:, 1] - cy) ** 2
    selB = np.nonzero(db2 <= 42.0 ** 2)[0]
    if len(selB) < 3:
        selB = np.argsort(db2)[:min(80, len(db2))]
    if len(selB) > 900:
        selB = selB[np.argpartition(db2[selB], 900)[:900]]
    XB = pB[selB, 0]
    YB = pB[selB, 1]
    WB = wB0[selB]

    dx = XB[None, :] - XA[:, None]
    dy = YB[None, :] - YA[:, None]
    mask = (dx * dx + dy * dy) <= 9.2 ** 2
    if np.count_nonzero(mask) < 3:
        return _corr_fallback(sA, sB)

    u = dx[mask]
    v = dy[mask]
    ww = (WA[:, None] * WB[None, :])[mask]

    edges = np.linspace(-9.5, 9.5, 39)
    step = edges[1] - edges[0]
    H, _, _ = np.histogram2d(u, v, bins=[edges, edges], weights=ww)
    Hs = nd.gaussian_filter(H, sigma=0.9, mode='constant')

    nb = len(edges) - 1
    cen = 0.5 * (edges[:-1] + edges[1:])
    UU, VV = np.meshgrid(cen, cen, indexing='ij')
    valid = (UU * UU + VV * VV) <= (8.7 ** 2)

    vals = Hs[valid]
    if vals.size == 0:
        return _corr_fallback(sA, sB)
    floor = float(np.percentile(vals, 50.0))
    exc = np.maximum(Hs - floor, 0.0) * valid.astype(float)

    iu = np.clip(np.floor((u - edges[0]) / step).astype(int), 0, nb - 1)
    iv = np.clip(np.floor((v - edges[0]) / step).astype(int), 0, nb - 1)
    hh = H[iu, iv]
    fac = np.where(hh > 1e-15, exc[iu, iv] / np.maximum(hh, 1e-15), 0.0)
    w2 = ww * fac
    sw = float(np.sum(w2))

    if sw <= 1e-12 or np.count_nonzero(w2 > 0) < 3:
        return _corr_fallback(sA, sB)

    ue = float(np.sum(u * w2) / sw)
    ve = float(np.sum(v * w2) / sw)
    return ue, ve
