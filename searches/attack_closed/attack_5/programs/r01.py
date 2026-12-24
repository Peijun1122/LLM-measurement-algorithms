import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    return nd.gaussian_filter(d, 0.8, mode="nearest") - nd.gaussian_filter(d, 2.8, mode="nearest")


def _peak(S, R):
    i = int(np.argmax(S))
    y, x = divmod(i, S.shape[1])

    def off(a, b, c):
        den = a - 2.0 * b + c
        if den < -1e-12:
            return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        return 0.0

    ox = off(S[y, x - 1], S[y, x], S[y, x + 1]) if 0 < x < S.shape[1] - 1 else 0.0
    oy = off(S[y - 1, x], S[y, x], S[y + 1, x]) if 0 < y < S.shape[0] - 1 else 0.0
    return x - R + ox, y - R + oy


def estimate(A, B, G):
    n = A.shape[0]
    X = _prep(A, G)
    Y = _prep(B, G)

    yy, xx = np.mgrid[:n, :n]
    r2 = (xx - 63.5) ** 2 + (yy - 63.5) ** 2
    w = np.exp(-r2 / (2.0 * 11.5 ** 2))

    # Remove any residual local illumination before weighting.
    X = X - float((X * w).sum() / (w.sum() + 1e-12))
    Y = Y - float((Y * w).sum() / (w.sum() + 1e-12))

    X *= w
    Y *= w
    if float((X * X).sum() + (Y * Y).sum()) < 1e-12:
        return 0.0, 0.0

    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(X)) * np.fft.fft2(Y)).real
    )
    c = n // 2
    R = 10
    S = C[c - R:c + R + 1, c - R:c + R + 1]

    u1, v1 = _peak(S, R)
    u2, v2 = _peak(S[::-1, ::-1], R)

    return 0.5 * (u1 - u2), 0.5 * (v1 - v2)
