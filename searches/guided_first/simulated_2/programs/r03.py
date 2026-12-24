import numpy as np
from scipy import ndimage as nd


def _gfit(l, m, r):
    l = max(float(l), 1e-6)
    m = max(float(m), 1e-6)
    r = max(float(r), 1e-6)
    d = 2.0 * np.log(m) - np.log(l) - np.log(r)
    if d <= 1e-12:
        return 0.0
    return float(np.clip(0.5 * (np.log(r) - np.log(l)) / d, -0.5, 0.5))


def _peak_sub(S):
    ny, nx = S.shape
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    q = float(S[j, i])
    fj = _gfit(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < ny - 1 else 0.0
    fi = _gfit(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < nx - 1 else 0.0
    return j, i, fi, fj, q


def _local(a, c, cy, cx, half, m):
    w = 2 * half + 1
    n = a.shape[0]
    y0, x0 = cy - half, cx - half
    if y0 - m < 0 or x0 - m < 0 or y0 + w + m > n or x0 + w + m > n:
        return 0.0, 0.0, 0.0
    P = a[y0:y0 + w, x0:x0 + w]
    P = P - P.mean()
    sp = float(np.sqrt((P * P).sum()))
    if sp < 1e-9:
        return 0.0, 0.0, 0.0
    R = c[y0 - m:y0 + w + m, x0 - m:x0 + w + m]
    V = np.lib.stride_tricks.sliding_window_view(R, (w, w))
    V = V - V.mean(axis=(-1, -2), keepdims=True)
    K = V.shape[0] * V.shape[1]
    Vf = V.reshape(K, w * w)
    num = Vf @ P.ravel()
    den = sp * np.sqrt(np.einsum('ij,ij->i', Vf, Vf)) + 1e-12
    S = (num / den).reshape(2 * m + 1, 2 * m + 1)
    j, i, fi, fj, q = _peak_sub(S)
    return (i - m) + fi, (j - m) + fj, q


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    # Remove camera-side static structure and residual slow illumination.
    a = A - G
    b = B - G
    a = a - nd.gaussian_filter(a, 6.0, mode='nearest')
    b = b - nd.gaussian_filter(b, 6.0, mode='nearest')
    a = nd.gaussian_filter(a, 0.55, mode='nearest')
    b = nd.gaussian_filter(b, 0.55, mode='nearest')
    s = np.sqrt(0.5 * (np.mean(a * a) + np.mean(b * b)))
    if not np.isfinite(s) or s < 1e-9:
        return 0.0, 0.0
    a = a / s
    b = b / s

    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    ctr = (n - 1) / 2.0

    # Coarse displacement: centre-weighted FFT cross-correlation.
    r2 = (X - ctr) ** 2 + (Y - ctr) ** 2
    win = np.exp(-r2 / (2.0 * 18.0 ** 2))
    aa = a * win
    bb = b * win
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    Cg = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2
    R = 12
    Sg = Cg[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(int(np.argmax(Sg)), Sg.shape)
    jj = int(np.clip(jj, 1, 2 * R - 1))
    ii = int(np.clip(ii, 1, 2 * R - 1))
    py, px = c0 - R + jj, c0 - R + ii
    fj = _gfit(Cg[py - 1, px], Cg[py, px], Cg[py + 1, px])
    fi = _gfit(Cg[py, px - 1], Cg[py, px], Cg[py, px + 1])
    u0 = float((px - c0) + fi)
    v0 = float((py - c0) + fj)

    U = np.full((n, n), u0)
    V = np.full((n, n), v0)
    bspl = nd.spline_filter(b, order=3, mode='nearest')

    passes = (
        (np.arange(22, 107, 21), 16, 3, 0.75),   # 5 x 5 nodes, 33 px windows
        (np.arange(14, 115, 12), 10, 2, 0.55),   # 9 x 9 nodes, 21 px windows
        (np.arange(12, 117, 8), 7, 2, 0.40),     # 14 x 14 nodes, 15 px windows
    )

    for ys, half, m, sig in passes:
        # Warp B by the current field: C(x) ~ A(x) when the field is right.
        Cw = nd.map_coordinates(
            bspl, [Y + V, X + U], order=3, mode='nearest', prefilter=False
        )
        ny = len(ys)
        Tx = np.zeros((ny, ny))
        Ty = np.zeros((ny, ny))
        Q = np.zeros((ny, ny))
        for bi, cy in enumerate(ys):
            cy = int(cy)
            for ci, cx in enumerate(ys):
                cx = int(cx)
                ex, ey, q = _local(a, Cw, cy, cx, half, m)
                Tx[bi, ci] = U[cy, cx] + ex
                Ty[bi, ci] = V[cy, cx] + ey
                Q[bi, ci] = max(q, 0.0)
        if Q.max() < 0.05:
            continue
        w = np.maximum(Q - 0.05, 0.0) ** 2
        sw = nd.gaussian_filter(w, sig, mode='nearest') + 1e-12
        Tx = nd.gaussian_filter(Tx * w, sig, mode='nearest') / sw
        Ty = nd.gaussian_filter(Ty * w, sig, mode='nearest') / sw
        step = float(ys[1] - ys[0])
        iy = (Y - float(ys[0])) / step
        ix = (X - float(ys[0])) / step
        U = nd.map_coordinates(Tx, [iy, ix], order=1, mode='nearest')
        V = nd.map_coordinates(Ty, [iy, ix], order=1, mode='nearest')

    k0 = (n - 10) // 2
    uu = float(np.mean(U[k0:k0 + 10, k0:k0 + 10]))
    vv = float(np.mean(V[k0:k0 + 10, k0:k0 + 10]))
    return uu, vv
