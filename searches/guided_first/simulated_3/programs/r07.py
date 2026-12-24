import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    z = np.asarray(I, float) - np.asarray(G, float)
    z = z - nd.gaussian_filter(z, 4.0, mode='nearest')
    neg = z[z < 0.0]
    if neg.size > 200:
        sig = -np.median(neg) / 0.67448975
    else:
        sig = 1.4826 * np.median(np.abs(z - np.median(z)))
    sig = max(float(sig), 1e-6)
    return np.maximum(z - 0.65 * sig, 0.0)


def _coarse(pa, pb):
    n = pa.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    rr = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    c = n // 2
    R = 10
    FB = np.fft.fft2(pb - np.mean(pb))
    cand = [(0.0, 0.0)]

    for s in (10.0, 18.0, 32.0, 48.0):
        w = np.exp(-rr / (2.0 * s * s))
        ma = np.sum(w * pa) / (np.sum(w) + 1e-12)
        C = np.fft.fftshift(
            np.fft.ifft2(np.conj(np.fft.fft2((pa - ma) * w)) * FB).real
        )
        sub = C[c - R:c + R + 1, c - R:c + R + 1]
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        py, px = c - R + iy, c - R + ix
        dx, dy = float(ix - R), float(iy - R)
        if 0 < px < n - 1:
            dx += _p3(C[py, px - 1], C[py, px], C[py, px + 1])
        if 0 < py < n - 1:
            dy += _p3(C[py - 1, px], C[py, px], C[py + 1, px])
        if np.isfinite(dx) and np.isfinite(dy):
            cand.append((dx, dy))

    wcache = []
    for s in (8.0, 14.0):
        w = np.exp(-rr / (2.0 * s * s))
        wcache.append((w, np.sum(w) + 1e-12))

    best = (0.0, 0.0)
    best_score = -1e12
    for u, v in cand:
        if abs(u) > 10.5 or abs(v) > 10.5:
            continue
        bs = nd.map_coordinates(pb, [Y + v, X + u], order=1, mode='nearest')
        sc = 0.0
        for w, sw in wcache:
            da = pa - np.sum(w * pa) / sw
            db = bs - np.sum(w * bs) / sw
            cov = np.sum(w * da * db)
            va = np.sum(w * da * da)
            vb = np.sum(w * db * db)
            if va > 1e-12 and vb > 1e-12:
                sc += cov / np.sqrt(va * vb)
        if np.isfinite(sc) and sc > best_score:
            best_score = sc
            best = (u, v)
    return best


def estimate(A, B, G):
    pa = _prep(A, G)
    pb = _prep(B, G)
    scale = np.percentile(np.concatenate([pa.ravel(), pb.ravel()]),
                          99.7) + 1e-6
    pa /= scale
    pb /= scale

    u0, v0 = _coarse(pa, pb)

    # Central 80x80 working crop, centered exactly at global (63.5, 63.5).
    k0, m = 24, 80
    ac = np.array(pa[k0:k0 + m, k0:k0 + m], float, copy=True)
    bc = np.array(pb[k0:k0 + m, k0:k0 + m], float, copy=True)

    Y, X = np.mgrid[:m, :m].astype(float)
    c = (m - 1) / 2.0
    L = 24.0
    xs = (X - c) / L
    ys = (Y - c) / L

    # Basis = affine terms + 5x5 Gaussian free-form deformation nodes.
    basis = [np.ones((m, m)), xs, ys]
    node_offsets = [-28.0, -14.0, 0.0, 14.0, 28.0]
    rbf_sig = 15.0
    for oy in node_offsets:
        for ox in node_offsets:
            d2 = (X - (c + ox)) ** 2 + (Y - (c + oy)) ** 2
            basis.append(np.exp(-d2 / (2.0 * rbf_sig * rbf_sig)))
    basis = np.stack(basis, axis=0)
    K = basis.shape[0]          # 28
    NN = 25

    # Curvature penalty on the 5x5 node lattice.
    rows = []
    for gy in range(5):
        for gx in range(1, 4):
            row = np.zeros(NN)
            row[gy * 5 + gx - 1] = 1.0
            row[gy * 5 + gx] = -2.0
            row[gy * 5 + gx + 1] = 1.0
            rows.append(row)
    for gy in range(1, 4):
        for gx in range(5):
            row = np.zeros(NN)
            row[(gy - 1) * 5 + gx] = 1.0
            row[gy * 5 + gx] = -2.0
            row[(gy + 1) * 5 + gx] = 1.0
            rows.append(row)
    Dpen = np.stack(rows, axis=0)
    P = Dpen.T @ Dpen

    pv = np.zeros(2 * K, dtype=float)
    pv[0] = u0
    pv[K] = v0

    def field(p):
        U = np.tensordot(p[:K], basis, axes=([0], [0]))
        V = np.tensordot(p[K:], basis, axes=([0], [0]))
        return U, V

    def warp_only(p, b, order):
        U, V = field(p)
        yy, xx = Y + V, X + U
        bw = nd.map_coordinates(b, [yy, xx], order=order, mode='nearest')
        valid = ((yy >= 0.0) & (yy <= m - 1) &
                 (xx >= 0.0) & (xx <= m - 1))
        return bw, valid

    def stage(p, sg, sigw, use_rbf, iters, order, lam):
        if sg > 0.0:
            a = nd.gaussian_filter(ac, sg, mode='nearest')
            b = nd.gaussian_filter(bc, sg, mode='nearest')
        else:
            a, b = ac, bc

        by_, bx_ = np.gradient(b)
        r2 = (X - c) ** 2 + (Y - c) ** 2
        w0 = np.exp(-r2 / (2.0 * sigw * sigw))
        supp = w0 > 0.05
        if np.any(supp):
            amp = max(float(np.percentile(a[supp], 99.0)),
                      float(np.percentile(b[supp], 99.0)), 1e-4)
        else:
            amp = 1.0

        for _ in range(iters):
            U, V = field(p)
            yy, xx = Y + V, X + U
            bw = nd.map_coordinates(b, [yy, xx], order=order, mode='nearest')
            gx = nd.map_coordinates(bx_, [yy, xx], order=1, mode='nearest')
            gy = nd.map_coordinates(by_, [yy, xx], order=1, mode='nearest')
            valid = ((yy >= 0.0) & (yy <= m - 1) &
                     (xx >= 0.0) & (xx <= m - 1))
            r = bw - a
            sw = w0 * valid
            den = float(np.sum(sw)) + 1e-12
            rms = np.sqrt(float(np.sum(sw * r * r)) / den)
            sc = max(float(rms), 0.05 * amp, 1e-6)
            cc = 2.0 * sc
            rw = 1.0 / (1.0 + (r / cc) ** 2)
            wf = (sw * rw).ravel()

            if use_rbf:
                cols = [(gx * basis[k]).ravel() for k in range(K)]
                cols += [(gy * basis[k]).ravel() for k in range(K)]
                J = np.stack(cols, axis=1)
                dim = 2 * K
            else:
                cols = [(gx * basis[k]).ravel() for k in range(3)]
                cols += [(gy * basis[k]).ravel() for k in range(3)]
                J = np.stack(cols, axis=1)
                dim = 6

            H = J.T @ (J * wf[:, None])
            rhs = J.T @ (wf * r.ravel())
            tr = float(np.trace(H)) + 1e-12
            H += np.eye(dim) * (1e-6 * tr + 1e-9)

            if use_rbf:
                le = lam * tr / float(dim)
                idx_u = np.arange(3, K)
                idx_v = np.arange(K + 3, 2 * K)
                H[np.ix_(idx_u, idx_u)] += le * P
                H[np.ix_(idx_v, idx_v)] += le * P
                H[np.arange(3, K), np.arange(3, K)] += 2e-4 * tr / dim
                H[np.arange(K + 3, 2 * K),
                  np.arange(K + 3, 2 * K)] += 2e-4 * tr / dim

            try:
                d = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(d)):
                break

            dp = np.zeros(2 * K, dtype=float)
            if use_rbf:
                dp[:K] = d[:K]
                dp[K:] = d[K:]
            else:
                dp[:3] = d[:3]
                dp[K:K + 3] = d[3:6]

            dU, dV = field(dp)
            md = max(float(np.max(np.abs(dU[supp]))) if np.any(supp) else 0.0,
                     float(np.max(np.abs(dV[supp]))) if np.any(supp) else 0.0)
            if md > 1.8 and md > 0.0:
                dp *= 1.8 / md
                dU *= 1.8 / md
                dV *= 1.8 / md
                md = 1.8

            old_loss = float(np.sum(w0 * valid *
                                    np.log1p((r / cc) ** 2)))
            accepted = False
            use_alpha = 0.0
            for alpha in (1.0, 0.5, 0.25, 0.125):
                pn = p + alpha * dp
                bwn, validn = warp_only(pn, b, order)
                rn = bwn - a
                nl = float(np.sum(w0 * validn *
                                  np.log1p((rn / cc) ** 2)))
                if np.isfinite(nl) and nl < old_loss - 1e-10:
                    p = pn
                    accepted = True
                    use_alpha = alpha
                    break

            if not accepted:
                break
            if use_alpha * md < 2e-3:
                break
        return p

    pv = stage(pv, 1.4, 27.0, False, 5, 3, 0.0)
    pv = stage(pv, 0.7, 21.0, False, 4, 3, 0.0)
    pv = stage(pv, 0.7, 17.0, True, 4, 3, 0.015)
    pv = stage(pv, 0.0, 12.5, True, 5, 3, 0.008)

    # Mean field over the central 10x10 pixels: global 59..68 = local 35..44.
    bmean = basis[:, 35:45, 35:45].mean(axis=(1, 2))
    u = float(np.dot(pv[:K], bmean))
    v = float(np.dot(pv[K:], bmean))

    if (not np.isfinite(u)) or (not np.isfinite(v)):
        u, v = float(u0), float(v0)
    if u * u + v * v > 14.0 * 14.0:
        u, v = float(u0), float(v0)
    if abs(u - u0) + abs(v - v0) > 12.5:
        u, v = float(u0), float(v0)

    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
