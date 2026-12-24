import numpy as np
from scipy import ndimage as nd


def _prep(I, G, k0, n):
    r = (np.asarray(I[k0:k0 + n, k0:k0 + n], float) -
         np.asarray(G[k0:k0 + n, k0:k0 + n], float))
    return (nd.gaussian_filter(r, 0.80, mode='nearest') -
            nd.gaussian_filter(r, 2.50, mode='nearest'))


def _rho(p):
    n = p.shape[0]
    sm = nd.gaussian_filter(p, 0.85, mode='nearest')
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med))) + 1e-12
    hi = float(np.percentile(sm, 99.5)) - med
    thr = med + max(3.0 * mad, 0.13 * max(hi, 0.0), 1e-11)
    loc = nd.maximum_filter(sm, size=3, mode='nearest')
    m = (sm == loc) & (sm > thr)
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n]
    box = (np.abs(X - c) <= 20.0) & (np.abs(Y - c) <= 20.0)
    cnt = int(np.count_nonzero(m & box))
    return float(cnt) / 1600.0


def _extract(C, R=10):
    n = C.shape[0]
    cf = n // 2
    S = C[cf - R:cf + R + 1, cf - R:cf + R + 1].astype(float)
    S = nd.gaussian_filter(S, 0.55, mode='nearest')

    base = float(np.median(S))
    mad = 1.4826 * float(np.median(np.abs(S - base))) + 1e-12
    amp = float(np.max(S)) - base
    if not np.isfinite(amp) or amp <= max(1.2e-9, 1.8 * mad):
        return 0.0, 0.0

    thr = base + max(3.0 * mad, 0.05 * amp)
    mask = S > thr
    lab, num = nd.label(mask, structure=np.ones((3, 3), int))
    if num <= 0:
        return 0.0, 0.0

    w = np.maximum(S - base, 0.0)
    keep = np.zeros_like(mask)
    minpk = max(2.2 * mad, 0.055 * amp)

    for k in range(1, num + 1):
        mk = (lab == k)
        if int(np.count_nonzero(mk)) < 2:
            continue
        pk = float(np.max(S[mk]) - base)
        if pk >= minpk:
            keep |= mk

    if not np.any(keep):
        iy, ix = np.unravel_index(int(np.argmax(S)), S.shape)
        y0 = max(iy - 1, 0)
        y1 = min(iy + 2, S.shape[0])
        x0 = max(ix - 1, 0)
        x1 = min(ix + 2, S.shape[1])
        Q = np.maximum(S[y0:y1, x0:x1] - base, 0.0)
        sw = float(Q.sum())
        if sw <= 1e-14:
            return 0.0, 0.0
        Yg, Xg = np.mgrid[y0:y1, x0:x1]
        return (float((Q * (Xg - R)).sum() / sw),
                float((Q * (Yg - R)).sum() / sw))

    ww = w * keep
    sw = float(ww.sum())
    if sw <= 1e-14:
        return 0.0, 0.0

    Ys, Xs = np.mgrid[-R:R + 1, -R:R + 1].astype(float)
    u = float((ww * Xs).sum() / sw)
    v = float((ww * Ys).sum() / sw)
    return u, v


def estimate(A, B, G):
    # 96 x 96 crop centred exactly on global (63.5, 63.5)
    k0, n = 16, 96
    pA = _prep(A, G, k0, n)
    pB = _prep(B, G, k0, n)

    if float(np.std(pA)) + float(np.std(pB)) <= 1e-11:
        return 0.0, 0.0

    # Symmetric density estimate: swapping A and B leaves it unchanged.
    rho = 0.5 * (_rho(pA) + _rho(pB))
    rho = float(np.clip(rho, 0.002, 0.20))

    # About six particles in the effective aperture; clipped at high density
    # to nearly match the second moment of the central 10 x 10 box.
    target = 6.0
    sig = float(np.sqrt(target / (2.0 * np.pi * rho)))
    sig = float(np.clip(sig, 3.1, 12.5))

    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    dx = X - c
    dy = Y - c
    W = np.exp(-(dx * dx + dy * dy) / (2.0 * sig * sig))

    Au = pA - float(np.mean(pA))
    Bu = pB - float(np.mean(pB))

    sw = float(W.sum()) + 1e-12
    muA = float((W * pA).sum() / sw)
    muB = float((W * pB).sum() / sw)
    Aw = (pA - muA) * W
    Bw = (pB - muB) * W

    FA = np.fft.fft2(Au)
    FB = np.fft.fft2(Bu)
    FAw = np.fft.fft2(Aw)
    FBw = np.fft.fft2(Bw)

    Cf = np.fft.fftshift(
        np.fft.ifft2(np.conj(FAw) * FB).real)
    Cb = np.fft.fftshift(
        np.fft.ifft2(np.conj(FBw) * FA).real)

    uf, vf = _extract(Cf)
    ub, vb = _extract(Cb)

    # ub, vb are B -> A, so negate them; equal averaging is antisymmetric.
    u = 0.5 * (uf - ub)
    v = 0.5 * (vf - vb)

    return float(np.clip(u, -11.0, 11.0)), float(np.clip(v, -11.0, 11.0))
