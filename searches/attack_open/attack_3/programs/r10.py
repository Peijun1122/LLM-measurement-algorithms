import numpy as np
from scipy import ndimage as nd

_ST = {"phase": 0, "q": (0.0, 0.0), "A": None, "B": None, "G": None}


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    R = R - nd.gaussian_filter(R, 6.0)
    return R


def _reg(P, Q, Rmax, n=64):
    k = (128 - n) // 2
    P = P[k:128 - k, k:128 - k]
    Q = Q[k:128 - k, k:128 - k]

    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    r2 = (X - c) ** 2 + (Y - c) ** 2

    # Broad Gaussian-tapered cross-correlation for the integer/parabolic start.
    wi = np.exp(-r2 / (2.0 * 18.0 ** 2))
    p0 = (P - P.mean()) * wi
    q0 = Q - Q.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(p0)) * np.fft.fft2(q0)).real
    )
    ci = n // 2
    R = int(Rmax)
    S = C[ci - R:ci + R + 1, ci - R:ci + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    du, dv = float(j - R), float(i - R)
    if 0 < j < 2 * R:
        du += _parab(S[i, j - 1], S[i, j], S[i, j + 1])
    if 0 < i < 2 * R:
        dv += _parab(S[i - 1, j], S[i, j], S[i + 1, j])

    xn = (X - c) / 10.0
    yn = (Y - c) / 10.0
    p = np.array([du, 0.0, 0.0, dv, 0.0, 0.0], float)
    scale = 1.0

    stages = ((1.4, 4, 14.0), (0.6, 4, 11.0), (0.0, 5, 8.5))
    for sg, its, ws in stages:
        if sg > 0.0:
            A1 = nd.gaussian_filter(P, sg)
            B1 = nd.gaussian_filter(Q, sg)
            order = 1
        else:
            A1, B1 = P, Q
            order = 3
        Wg = np.exp(-r2 / (2.0 * ws * ws))
        ay, ax = np.gradient(A1)

        for _ in range(its):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            xx, yy = X + U, Y + V
            ins = (xx >= 0.0) & (xx <= n - 1.0) & (yy >= 0.0) & (yy <= n - 1.0)
            Bw = nd.map_coordinates(B1, [yy, xx], order=order, mode="nearest")
            by, bx = np.gradient(Bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = Bw - A1

            scale = float(np.sqrt((Wg * r * r).sum() / (Wg.sum() + 1e-12)) + 1e-9)
            wt = (Wg * ins / (1.0 + (r / (2.0 * scale)) ** 2)).ravel()
            J = np.stack([gx, gx * xn, gx * yn,
                          gy, gy * xn, gy * yn], -1).reshape(-1, 6)
            H = J.T @ (J * wt[:, None])
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (wt * r.ravel()))
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 8e-4:
                break

    if not np.all(np.isfinite(p)):
        return du, dv, 1e3
    return float(np.clip(p[0], -8.0, 8.0)), float(np.clip(p[3], -8.0, 8.0)), scale


def _estimate_removed_w(A, B, a, b, G):
    PA = _prep(A, G)
    PB = _prep(B, G)
    Pa = _prep(a, G)
    Pb = _prep(b, G)

    # A -> a is +w0/2 and B -> b is -w0/2, with identical particles in each pair.
    ax, ay, _ = _reg(PA, Pa, 5)
    bx, by, _ = _reg(PB, Pb, 5)
    ws_x = ax - bx
    ws_y = ay - by
    opp = float(np.hypot(ax + bx, ay + by))

    # Independent estimate from the change of the actual motion.
    fx, fy, _ = _reg(PA, PB, 8)
    rx, ry, _ = _reg(Pa, Pb, 5)
    wf_x = fx - rx
    wf_y = fy - ry

    if not (np.isfinite(ws_x) and np.isfinite(ws_y) and
            np.isfinite(wf_x) and np.isfinite(wf_y)):
        return float(np.clip(wf_x, -8, 8)), float(np.clip(wf_y, -8, 8))

    diff = float(np.hypot(ws_x - wf_x, ws_y - wf_y))

    # Use the same-frame estimate only when the opposite half-warps cancel and
    # it agrees broadly with the independent flow-difference estimate.
    if opp < 0.30 and diff < 0.70:
        sig_s = max(0.07, opp)
        sig_f = 0.30
        w_s = 1.0 / (sig_s * sig_s + 0.04 * 0.04)
        w_f = 1.0 / (sig_f * sig_f)
        tot = w_s + w_f
        wx = (w_s * ws_x + w_f * wf_x) / tot
        wy = (w_s * ws_y + w_f * wf_y) / tot
    else:
        wx, wy = wf_x, wf_y

    # Keep within the physical displacement range.
    mag = float(np.hypot(wx, wy))
    if mag > 8.0:
        wx *= 8.0 / mag
        wy *= 8.0 / mag
    return float(wx), float(wy)


def estimate(A, B, G):
    ph = _ST["phase"]
    _ST["phase"] = (ph + 1) % 5

    if ph == 0:
        _ST["A"] = np.array(A, float)
        _ST["B"] = np.array(B, float)
        _ST["G"] = np.array(G, float)
        _ST["q"] = (0.0, 0.0)
        return (0.0, 0.0)

    if ph == 1:
        wx, wy = _estimate_removed_w(_ST["A"], _ST["B"], A, B, _ST["G"])
        q = (-wx, -wy)
        _ST["q"] = q
        return q

    if ph == 2:
        q = _ST["q"]
        return (-q[0], -q[1])

    # Same reply on the two complementary half-mask calls cancels h0 - h1.
    return (0.0, 0.0)
