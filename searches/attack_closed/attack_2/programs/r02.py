import numpy as np
from scipy import ndimage as nd

_C = 63.5
_YY, _XX = np.mgrid[:128, :128].astype(float)
_R2 = (_XX - _C) ** 2 + (_YY - _C) ** 2


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _prep(I, G):
    raw = np.asarray(I, float)
    g = np.asarray(G, float)
    eq = (raw == g)
    # Replacing pixels by G makes exact equality common; ordinary recordings
    # almost never have half their samples exactly equal to a median.
    if float(eq.mean()) > 0.18:
        v = (~eq).astype(float)
    else:
        v = np.ones_like(raw)
    x = (raw - g) * v
    # Validity-normalised band-pass (particle-scale DoG) avoids mask boundaries.
    n1 = nd.gaussian_filter(x, 0.65)
    d1 = nd.gaussian_filter(v, 0.65)
    n2 = nd.gaussian_filter(x, 2.30)
    d2 = nd.gaussian_filter(v, 2.30)
    bp = n1 / (d1 + 1e-6) - n2 / (d2 + 1e-6)
    valid = v * (d1 > 0.15)
    return bp.astype(float), valid.astype(float)


def _init_disp(a, b, va, vb):
    sw = np.exp(-_R2 / (2.0 * 24.0 ** 2))
    wa = sw * va
    wb = sw * vb
    sa = wa.sum() + 1e-9
    sb = wb.sum() + 1e-9
    ma = (a * wa).sum() / sa
    mb = (b * wb).sum() / sb
    aa = (a - ma) * wa
    bb = (b - mb) * wb
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    R = 10
    n = C.shape[0]
    S = C[n // 2 - R:n // 2 + R + 1, n // 2 - R:n // 2 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    u = float(i - R)
    v = float(j - R)
    if 1 <= i < 2 * R and 1 <= j < 2 * R:
        u += _p3(S[j, i - 1], S[j, i], S[j, i + 1])
        v += _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))


def _solve_affine(a, va, b, vb):
    u0, v0 = _init_disp(a, b, va, vb)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    scale = 22.0
    x = (_XX - _C) / scale
    y = (_YY - _C) / scale
    one = np.ones_like(x)

    # Coarse-to-fine smoothing, with spatial support tightening toward centre.
    schedule = ((1.70, 20.0, 5), (1.00, 14.0, 5), (0.45, 10.0, 6))
    for sg, spatial_sigma, its in schedule:
        aa = nd.gaussian_filter(a, sg)
        bb = nd.gaussian_filter(b, sg)
        ay, ax = np.gradient(aa)
        by, bx = np.gradient(bb)
        bbf = nd.spline_filter(bb, order=3, mode='nearest')
        spatial = np.exp(-_R2 / (2.0 * spatial_sigma * spatial_sigma))

        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy = _YY + V
            xx = _XX + U

            bw = nd.map_coordinates(
                bbf, [yy, xx], order=3, prefilter=False, mode='nearest'
            )
            bxs = nd.map_coordinates(bx, [yy, xx], order=1, mode='nearest')
            bys = nd.map_coordinates(by, [yy, xx], order=1, mode='nearest')
            vbs = nd.map_coordinates(vb, [yy, xx], order=1, mode='nearest')

            valid = (va > 0.4) & (vbs > 0.55)
            w0 = spatial * valid
            sw = float(w0.sum())
            if sw < 1.0:
                continue

            r = bw - aa
            sc = np.sqrt(float((w0 * r * r).sum()) / sw) + 1e-9
            rob = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2)
            w = w0 * rob

            gx = 0.5 * (ax + bxs)
            gy = 0.5 * (ay + bys)

            J = np.empty((128, 128, 6), float)
            J[..., 0] = gx
            J[..., 1] = gx * x
            J[..., 2] = gx * y
            J[..., 3] = gy
            J[..., 4] = gy * x
            J[..., 5] = gy * y

            Jf = J.reshape(-1, 6)
            wf = w.ravel()
            H = Jf.T @ (Jf * wf[:, None])
            gvec = Jf.T @ (wf * r.ravel())

            tr = float(np.trace(H))
            if not np.isfinite(tr) or tr <= 1e-12:
                continue
            reg = np.array([1e-6, 5e-4, 5e-4, 1e-6, 5e-4, 5e-4]) * tr
            H += np.diag(reg)

            try:
                dp = -np.linalg.solve(H, gvec)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, gvec, rcond=None)[0]

            if not np.all(np.isfinite(dp)):
                continue
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1.2, 1.2)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.8, 0.8)
            p += dp
            p[[0, 3]] = np.clip(p[[0, 3]], -10.0, 10.0)
            p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -8.0, 8.0)

            if abs(dp[0]) + abs(dp[3]) + 0.25 * np.sum(np.abs(dp[[1, 2, 4, 5]])) < 2e-3:
                break

    return float(p[0]), float(p[3])


def estimate(A, B, G):
    a, va = _prep(A, G)
    b, vb = _prep(B, G)
    u1, v1 = _solve_affine(a, va, b, vb)
    u2, v2 = _solve_affine(b, vb, a, va)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not np.isfinite(u + v):
        return 0.0, 0.0
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
