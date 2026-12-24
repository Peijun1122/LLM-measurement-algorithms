import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial(A, B):
    q = 80
    k = (A.shape[0] - q) // 2
    a0 = A[k:k + q, k:k + q]
    b0 = B[k:k + q, k:k + q]
    yy, xx = np.mgrid[:q, :q]
    c = (q - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 13.0 ** 2))
    a = (a0 - (a0 * w).sum() / (w.sum() + 1e-12)) * w
    b = b0 - b0.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 11
    cc = q // 2
    S = corr[cc - R:cc + R + 1, cc - R:cc + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = int(np.clip(i, 1, 2 * R - 1))
    j = int(np.clip(j, 1, 2 * R - 1))
    du = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
    dv = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
    return float(du), float(dv)


def _noise_sigma(X):
    med = float(np.median(X))
    neg = med - X[X < med]
    if neg.size < 20:
        return float(np.std(X) + 1e-6)
    return float(max(np.median(neg) / 0.67448975, 1e-6))


_Y, _X = np.mgrid[:128, :128].astype(float)


def estimate(A, B, G):
    A = np.asarray(A, float) - np.asarray(G, float)
    B = np.asarray(B, float) - np.asarray(G, float)
    A -= np.median(A)
    B -= np.median(B)

    noise = max(_noise_sigma(A), _noise_sigma(B))
    u0, v0 = _initial(A, B)

    U = np.full((128, 128), u0, float)
    V = np.full((128, 128), v0, float)

    # (image blur, local LK window sigma, field diffusion, iterations)
    stages = (
        (1.4, 9.0, 3.5, 5),
        (0.75, 6.0, 2.2, 5),
        (0.0, 4.2, 1.4, 6),
    )

    for sigma, win, smooth, iters in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(A, sigma, mode='nearest')
            b = nd.gaussian_filter(B, sigma, mode='nearest')
        else:
            a = A
            b = B
        ay, ax = np.gradient(a)
        bs = nd.spline_filter(b, order=3, mode='nearest')

        for it in range(iters):
            yy = _Y + V
            xx = _X + U
            bw = nd.map_coordinates(
                bs, [yy, xx], order=3, mode='nearest', prefilter=False
            )
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a
            inside = ((yy >= 0.0) & (yy <= 127.0) &
                      (xx >= 0.0) & (xx <= 127.0))

            # Robust weighting against entering/leaving particles and
            # background subtraction residuals.
            rr = r[inside]
            if rr.size > 32:
                sc = 1.4826 * float(np.median(np.abs(rr - np.median(rr))))
            else:
                sc = float(np.std(r))
            sc = max(sc, 1.5 * noise, 1e-4)
            c = 3.0 * sc
            wr = inside / (1.0 + (r / c) ** 2)

            jxx = nd.gaussian_filter(wr * gx * gx, win, mode='nearest')
            jxy = nd.gaussian_filter(wr * gx * gy, win, mode='nearest')
            jyy = nd.gaussian_filter(wr * gy * gy, win, mode='nearest')
            rx = nd.gaussian_filter(wr * gx * r, win, mode='nearest')
            ry = nd.gaussian_filter(wr * gy * r, win, mode='nearest')

            tr = jxx + jyy
            eps = 1.5e-3 * tr + 1e-9
            hxx = jxx + eps
            hyy = jyy + eps
            det = hxx * hyy - jxy * jxy
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)

            du = -(hyy * rx - jxy * ry) / det
            dv = -(hxx * ry - jxy * rx) / det
            du = np.clip(du, -0.9, 0.9)
            dv = np.clip(dv, -0.9, 0.9)

            du = nd.gaussian_filter(du, smooth, mode='nearest')
            dv = nd.gaussian_filter(dv, smooth, mode='nearest')

            U += du
            V += dv
            U = np.clip(U, -12.0, 12.0)
            V = np.clip(V, -12.0, 12.0)

            if float(np.max(np.abs(du))) + float(np.max(np.abs(dv))) < 1e-3:
                break

    u = float(np.mean(U[59:69, 59:69]))
    v = float(np.mean(V[59:69, 59:69]))
    return u, v
