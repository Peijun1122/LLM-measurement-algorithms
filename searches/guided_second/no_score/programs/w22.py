import numpy as np
from scipy import ndimage as nd


def estimate(A, B, G):
    n = 128
    P = np.asarray(A, dtype=float) - np.asarray(G, dtype=float)
    Q = np.asarray(B, dtype=float) - np.asarray(G, dtype=float)

    # remove any slowly-varying residual camera background, keep tracer contrast
    P -= nd.gaussian_filter(P, 4.0)
    Q -= nd.gaussian_filter(Q, 4.0)

    sp = np.sqrt(np.mean(P * P)) + 1e-12
    sq = np.sqrt(np.mean(Q * Q)) + 1e-12
    P /= sp
    Q /= sq

    # rough particle density / noise estimate for adaptive support
    med = np.median(P)
    mad = 1.4826 * np.median(np.abs(P - med))
    mad = max(float(mad), 0.05)
    local_max = nd.maximum_filter(P, size=3, mode="nearest")
    cnt = int(np.count_nonzero((P == local_max) & (P > 3.5 * mad)))
    rho = np.clip(cnt / float(n * n), 0.003, 0.12)
    sig = float(np.clip(np.sqrt(40.0 / (2.0 * np.pi * rho)), 12.0, 40.0))

    Y, X = np.mgrid[0:n, 0:n].astype(float)
    cx = cy = 63.5
    dx = X - cx
    dy = Y - cy
    r2 = dx * dx + dy * dy

    # ---------------- correlation initialisation ----------------
    si = float(np.clip(sig, 12.0, 22.0))
    wi = np.exp(-r2 / (2.0 * si * si))
    swi = wi.sum() + 1e-12
    aw = (P - np.sum(wi * P) / swi) * wi
    bw = (Q - np.sum(wi * Q) / swi) * wi
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real
    )

    R = 10
    S = C[n // 2 - R:n // 2 + R + 1, n // 2 - R:n // 2 + R + 1]
    mx = nd.maximum_filter(S, size=3, mode="constant", cval=-np.inf)
    ys, xs = np.nonzero(S == mx)
    vals = S[ys, xs]
    order = np.argsort(-vals)

    def _off(l, m, r):
        d = l - 2.0 * m + r
        if d >= -1e-12:
            return 0.0
        return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))

    cands = []
    for k in order:
        j = int(ys[k])
        i = int(xs[k])
        val = float(S[j, i])
        ox = _off(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < 2 * R else 0.0
        oy = _off(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < 2 * R else 0.0
        u = float(i - R + ox)
        v = float(j - R + oy)
        if abs(u) > 9.2 or abs(v) > 9.2:
            continue
        if all((u - c[0]) ** 2 + (v - c[1]) ** 2 > 6.0 for c in cands):
            cands.append((u, v, val))
        if len(cands) >= 3:
            break
    if not cands:
        cands = [(0.0, 0.0, 0.0)]
    nc = 1
    if len(cands) > 1 and cands[1][2] > 0.32 * cands[0][2] and cands[1][2] > 0.0:
        nc = 2

    # ---------------- smoothed image cache ----------------
    cache = {}

    def imgs(sm):
        key = round(float(sm), 3)
        if key not in cache:
            if key == 0.0:
                ps, qs = P, Q
            else:
                ps = nd.gaussian_filter(P, key)
                qs = nd.gaussian_filter(Q, key)
            ay, ax = np.gradient(ps)
            cache[key] = (ps, qs, ay, ax)
        return cache[key]

    # polynomial coordinates, fixed normalisation by final support
    xg = dx / sig
    yg = dy / sig
    xg2 = xg * xg
    yg2 = yg * yg
    xyg = xg * yg

    N = n * n
    B3 = np.stack([np.ones(N), xg.ravel(), yg.ravel()], axis=1)
    B6 = np.stack(
        [np.ones(N), xg.ravel(), yg.ravel(), xg2.ravel(), xyg.ravel(), yg2.ravel()],
        axis=1,
    )

    def field(p):
        U = (p[0] + p[1] * xg + p[2] * yg +
             p[3] * xg2 + p[4] * xyg + p[5] * yg2)
        V = (p[6] + p[7] * xg + p[8] * yg +
             p[9] * xg2 + p[10] * xyg + p[11] * yg2)
        return U, V

    # ---------------- multi-stage registration ----------------
    final_sm = 0.4 if mad > 0.45 else 0.0
    s0 = float(np.clip(0.55 * sig, 9.0, 22.0))
    s1 = float(np.clip(0.82 * sig, 10.5, 34.0))
    stage_specs = (
        (s0, 3, 1.0, 5),
        (s1, 6, 0.5, 5),
        (sig, 6, final_sm, 5),
    )

    stage_data = []
    for ss, nb, sm, its in stage_specs:
        ps, qs, ay, ax = imgs(sm)
        w0 = np.exp(-r2 / (2.0 * ss * ss)).ravel()
        stage_data.append((w0, nb, ps, qs, ay.ravel(), ax.ravel(), its))

    def run_lk(u0, v0):
        p = np.zeros(12, dtype=float)
        p[0] = u0
        p[6] = v0
        idx_aff = np.array([0, 1, 2, 6, 7, 8])
        mask_quad = np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 11])

        for w0, nb, a_img, q_img, ayf, axf, its in stage_data:
            af = a_img.ravel()
            for _ in range(its):
                U, V = field(p)
                Uc = np.clip(U, -20.0, 20.0)
                Vc = np.clip(V, -20.0, 20.0)
                xx = X + Uc
                yy = Y + Vc
                qw = nd.map_coordinates(q_img, [yy, xx], order=3, mode="nearest")
                qy, qx = np.gradient(qw)
                rf = qw.ravel() - af

                valid = ((xx >= 0.0) & (xx <= n - 1.0) &
                         (yy >= 0.0) & (yy <= n - 1.0)).ravel()
                ww = w0 * valid
                sw = ww.sum() + 1e-12
                sc = np.sqrt(np.dot(ww, rf * rf) / sw) + 1e-12
                wv = ww / (1.0 + (rf / (2.0 * sc)) ** 2)

                gxf = 0.5 * (axf + qx.ravel())
                gyf = 0.5 * (ayf + qy.ravel())

                if nb == 3:
                    J = np.empty((N, 6), dtype=float)
                    J[:, :3] = gxf[:, None] * B3
                    J[:, 3:] = gyf[:, None] * B3
                    H = J.T @ (J * wv[:, None])
                    rhs = -(J.T @ (wv * rf))
                    tr = np.trace(H) / 6.0 + 1e-12
                    pen = np.array([1e-5, 1e-4, 1e-4, 1e-5, 1e-4, 1e-4]) * tr
                    H += np.diag(pen + 1e-12)
                    try:
                        dp = np.linalg.solve(H, rhs)
                    except Exception:
                        dp = np.linalg.lstsq(H, rhs, rcond=None)[0]
                    if not np.all(np.isfinite(dp)):
                        break
                    dp[0] = np.clip(dp[0], -1.0, 1.0)
                    dp[3] = np.clip(dp[3], -1.0, 1.0)
                    dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
                    p[idx_aff] += dp
                else:
                    J = np.empty((N, 12), dtype=float)
                    J[:, :6] = gxf[:, None] * B6
                    J[:, 6:] = gyf[:, None] * B6
                    H = J.T @ (J * wv[:, None])
                    rhs = -(J.T @ (wv * rf))
                    tr = np.trace(H) / 12.0 + 1e-12
                    pen = np.array(
                        [1e-5, 1e-4, 1e-4, 5e-3, 5e-3, 5e-3,
                         1e-5, 1e-4, 1e-4, 5e-3, 5e-3, 5e-3]
                    ) * tr
                    H += np.diag(pen + 1e-12)
                    try:
                        dp = np.linalg.solve(H, rhs)
                    except Exception:
                        dp = np.linalg.lstsq(H, rhs, rcond=None)[0]
                    if not np.all(np.isfinite(dp)):
                        break
                    dp[0] = np.clip(dp[0], -1.0, 1.0)
                    dp[6] = np.clip(dp[6], -1.0, 1.0)
                    dp[mask_quad] = np.clip(dp[mask_quad], -0.5, 0.5)
                    p += dp

                p[0] = np.clip(p[0], -11.0, 11.0)
                p[6] = np.clip(p[6], -11.0, 11.0)
                if np.max(np.abs(dp)) < 2e-3:
                    break
        return p

    # ---------------- candidate evaluation ----------------
    sev = float(np.clip(0.8 * sig, 10.5, 24.0))
    we0 = np.exp(-r2 / (2.0 * sev * sev))
    ps_e, qs_e, _, _ = imgs(final_sm)
    pse = ps_e.ravel()

    def score(p):
        U, V = field(p)
        Uc = np.clip(U, -20.0, 20.0)
        Vc = np.clip(V, -20.0, 20.0)
        xx = X + Uc
        yy = Y + Vc
        qw = nd.map_coordinates(qs_e, [yy, xx], order=3, mode="nearest")
        valid = ((xx >= 0.0) & (xx <= n - 1.0) &
                 (yy >= 0.0) & (yy <= n - 1.0))
        we = (we0 * valid).ravel()
        sw = we.sum() + 1e-12
        qf = qw.ravel()
        ma = np.dot(we, pse) / sw
        mb = np.dot(we, qf) / sw
        aa = pse - ma
        bb = qf - mb
        den = np.sqrt(np.dot(we, aa * aa) * np.dot(we, bb * bb)) + 1e-12
        return float(np.dot(we, aa * bb) / den)

    def central(p):
        c = 8.25 / (sig * sig)
        u = p[0] + (p[3] + p[5]) * c
        v = p[6] + (p[9] + p[11]) * c
        return float(u), float(v)

    best_p = None
    best_sc = -2.0
    for ci in range(nc):
        u0, v0, _ = cands[ci]
        p = run_lk(u0, v0)
        if not np.all(np.isfinite(p)):
            continue
        um, vm = central(p)
        if not (np.isfinite(um) and np.isfinite(vm)):
            continue
        if abs(um) > 11.0 or abs(vm) > 11.0:
            continue
        sc = score(p)
        if sc > best_sc:
            best_sc = sc
            best_p = p

    # fall back to the correlation peak if registration degraded
    u0, v0, _ = cands[0]
    p0 = np.zeros(12, dtype=float)
    p0[0] = u0
    p0[6] = v0
    sc0 = score(p0)
    if best_p is None or sc0 > best_sc + 0.01:
        best_p = p0

    u, v = central(best_p)
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)
    return u, v
