import numpy as np
from scipy import ndimage as nd


def _quad(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0 or not np.isfinite(d):
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Central 64 x 64 context, centred between pixels 63 and 64.
    n = 64
    k = (A.shape[0] - n) // 2
    sl = slice(k, k + n)
    fa = A[sl, sl] - G[sl, sl]
    fb = B[sl, sl] - G[sl, sl]

    # Band-pass particle enhancement: suppresses any imperfect static residual
    # and slow illumination drift while preserving 2-3 pixel tracers.
    def enhance(f):
        s = nd.gaussian_filter(f, 0.65, mode='nearest') - nd.gaussian_filter(f, 2.8, mode='nearest')
        med = float(np.median(s))
        mad = 1.4826 * float(np.median(np.abs(s - med)))
        s = s - med
        # Keep bright particles; soft rejection of pure noise.
        return np.clip(s - 0.15 * mad, 0.0, None)

    a = enhance(fa)
    b = enhance(fb)
    if a.max() <= 1e-12 or b.max() <= 1e-12:
        return 0.0, 0.0

    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    sigma_w = 10.5
    w = np.exp(-r2 / (2.0 * sigma_w * sigma_w))
    sw = np.sqrt(w)

    aw = a * sw
    bw = b * sw

    N = 128
    FA = np.fft.fft2(aw, s=(N, N))
    FB = np.fft.fft2(bw, s=(N, N))
    S = np.conj(FA) * FB

    # 4x Fourier interpolation of the linear cross-correlation (0.25 px grid).
    K = 4
    M = N * K
    h = N // 2
    H = np.zeros((M, M), dtype=complex)
    H[:h, :h] = S[:h, :h]
    H[:h, -h:] = S[:h, -h:]
    H[-h:, :h] = S[-h:, :h]
    H[-h:, -h:] = S[-h:, -h:]
    C = np.fft.fftshift(np.fft.ifft2(H).real) * (K * K)

    # Displacements 0..7.5 px; retain a little margin.
    R = 10 * K
    pad = 2
    cc = M // 2
    Cs = C[cc - R - pad:cc + R + pad + 1, cc - R - pad:cc + R + pad + 1]
    off = R + pad

    # Correct the small shift-dependent Gaussian taper.
    yy, xx = np.mgrid[:Cs.shape[0], :Cs.shape[1]].astype(float)
    uu = (xx - off) / K
    vv = (yy - off) / K
    Cs = Cs * np.exp((uu * uu + vv * vv) / (8.0 * sigma_w * sigma_w))

    # Mild smoothing stabilises sub-pixel peak fitting on noisy recordings.
    Sf = nd.gaussian_filter(Cs, 1.35, mode='nearest')
    med = float(np.median(Sf))
    mad = 1.4826 * float(np.median(np.abs(Sf - med)))
    peak_max = float(Sf.max())
    if peak_max - med <= 1e-12:
        return 0.0, 0.0

    mx = nd.maximum_filter(Sf, size=9, mode='nearest')
    mask = (Sf == mx) & (Sf > med + max(4.0 * mad, 0.16 * (peak_max - med)))
    mask[:3, :] = False
    mask[-3:, :] = False
    mask[:, :3] = False
    mask[:, -3:] = False
    py, px = np.where(mask)
    if len(py) == 0:
        j, i = np.unravel_index(np.argmax(Sf), Sf.shape)
        py = np.array([j])
        px = np.array([i])

    vals = Sf[py, px]
    order = np.argsort(vals)[::-1]

    peaks = []
    for idx in order:
        j = int(py[idx])
        i = int(px[idx])
        u = (i - off) / K
        v = (j - off) / K
        # Reject any peak beyond the physically plausible displacement.
        if u * u + v * v > 85.0:
            continue
        # Suppress duplicate noisy maxima belonging to the same correlation lobe.
        if any((u - pu) ** 2 + (v - pv) ** 2 < 2.1 ** 2 for pu, pv, _ in peaks):
            continue
        du = _quad(Sf[j, i - 1], Sf[j, i], Sf[j, i + 1])
        dv = _quad(Sf[j - 1, i], Sf[j, i], Sf[j + 1, i])
        u += du / K
        v += dv / K
        amp = max(float(Sf[j, i]) - med, 0.0)
        if amp > 0.0:
            peaks.append((u, v, amp))
        if len(peaks) >= 7:
            break

    if not peaks:
        j, i = np.unravel_index(np.argmax(Sf), Sf.shape)
        return float((i - off) / K), float((j - off) / K)

    # Amplitude-weighted average of all significant flow branches near the centre.
    strongest = max(p[2] for p in peaks)
    keep = [p for p in peaks if p[2] >= max(0.12 * strongest, 1e-12)]
    wts = np.array([p[2] for p in keep], dtype=float)
    us = np.array([p[0] for p in keep], dtype=float)
    vs = np.array([p[1] for p in keep], dtype=float)
    swt = float(wts.sum()) + 1e-12
    return float((wts * us).sum() / swt), float((wts * vs).sum() / swt)
