import numpy as np
from scipy import ndimage as nd


def _peak(C, R=10):
    n = C.shape[0]
    z = n // 2
    S = C[z - R:z + R + 1, z - R:z + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j, i = z - R + jj, z - R + ii

    def off(l, c, r):
        v = np.array([l, c, r], float)
        q = np.log(v) if np.all(v > 1e-12) else v
        den = q[0] - 2.0 * q[1] + q[2]
        if abs(den) < 1e-12 or not np.isfinite(den):
            return 0.0
        o = 0.5 * (q[0] - q[2]) / den
        return float(np.clip(o, -0.5, 0.5)) if np.isfinite(o) else 0.0

    ox = off(C[j, max(i - 1, 0)], C[j, i], C[j, min(i + 1, n - 1)])
    oy = off(C[max(j - 1, 0), i], C[j, i], C[min(j + 1, n - 1), i])
    return float(i - z + ox), float(j - z + oy)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    # Remove camera-side background, then suppress residual low frequencies/pixel noise.
    sa = A - G
    sb = B - G
    a = nd.gaussian_filter(sa, 0.8) - nd.gaussian_filter(sa, 4.0)
    b = nd.gaussian_filter(sb, 0.8) - nd.gaussian_filter(sb, 4.0)

    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    w = np.exp(-r2 / (2.0 * 13.0 ** 2))
    sw = w.sum() + 1e-12

    aw = w * (a - (w * a).sum() / sw)
    b0 = b - b.mean()
    FA = np.fft.fft2(aw)
    FB = np.fft.fft2(b0)
    P = np.conj(FA) * FB
    mag = np.abs(P)
    mm = mag.mean() + 1e-15

    cand = [(0.0, 0.0)]
    for reg in (0.02, 0.15, 0.8, 25.0):
        Q = P / (mag + reg * mm)
        C = np.fft.fftshift(np.fft.ifft2(Q).real)
        u, v = _peak(C, 10)
        cand.append((float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))))

    # Precompute the cubic interpolation of B and the constant weighted A correlation factor.
    bs = nd.spline_filter(b, order=3)
    wf = w.ravel()
    da = (a - (w * a).sum() / sw).ravel()
    wda = wf * da
    normA = float(np.dot(wf, da * da)) + 1e-12

    def evaluate(u, v):
        bw = nd.map_coordinates(bs, [Y + v, X + u], order=3,
                                mode='nearest', prefilter=False)
        bf = bw.ravel()
        bm = float(np.dot(wf, bf) / sw)
        db = bf - bm
        num = float(np.dot(wda, bf))
        varB = float(np.dot(wf, db * db))
        if varB <= 1e-14 or not np.isfinite(varB):
            return -1.0, bw, db
        return num / (np.sqrt(normA * varB) + 1e-12), bw, db

    best_u, best_v, best_score = 0.0, 0.0, -2.0
    for u, v in cand:
        s, _, _ = evaluate(u, v)
        if s > best_score:
            best_u, best_v, best_score = u, v, s

    u, v = best_u, best_v
    # Robust constant-shift Gauss-Newton refinement of weighted normalised correlation.
    for _ in range(5):
        score, bw, db = evaluate(u, v)
        if score > best_score:
            best_score = score
        gy, gx = np.gradient(bw)
        r = db - da
        sc = np.sqrt(np.dot(wf, r * r) / sw) + 1e-9
        wt = wf / (1.0 + (r / (2.5 * sc)) ** 2)
        gxf = gx.ravel()
        gyf = gy.ravel()
        Hxx = float(np.dot(wt, gxf * gxf))
        Hxy = float(np.dot(wt, gxf * gyf))
        Hyy = float(np.dot(wt, gyf * gyf))
        rx = -float(np.dot(wt, gxf * r))
        ry = -float(np.dot(wt, gyf * r))
        H = np.array([[Hxx + 1e-8 * (Hxx + Hyy), Hxy],
                      [Hxy, Hyy + 1e-8 * (Hxx + Hyy)]])
        try:
            du, dv = np.linalg.solve(H, np.array([rx, ry]))
        except np.linalg.LinAlgError:
            break
        step = np.hypot(du, dv)
        if step > 0.7:
            du *= 0.7 / step
            dv *= 0.7 / step

        nu = float(np.clip(u + du, -10.0, 10.0))
        nv = float(np.clip(v + dv, -10.0, 10.0))
        ns, _, _ = evaluate(nu, nv)
        if ns + 1e-8 < score:
            nu, nv = u + 0.35 * du, v + 0.35 * dv
            ns, _, _ = evaluate(nu, nv)
            if ns + 1e-8 < score:
                break

        u, v = nu, nv
        if ns > best_score:
            best_score, best_u, best_v = ns, u, v
        if abs(du) + abs(dv) < 2e-3:
            break

    return float(best_u), float(best_v)
