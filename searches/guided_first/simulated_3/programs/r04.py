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
    p = np.maximum(z - 0.65 * sig, 0.0)
    return p, z


def _coarse(pa, pb):
    n = pa.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    rr = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    c = n // 2
    R = 10
    b0 = pb - np.mean(pb)
    FB = np.fft.fft2(b0)
    cand = [(0.0, 0.0)]

    for s in (10.0, 18.0, 32.0, 48.0):
        w = np.exp(-rr / (2.0 * s * s))
        ma = np.sum(w * pa) / (np.sum(w) + 1e-12)
        a = (pa - ma) * w
        C = np.fft.fftshift(
            np.fft.ifft2(np.conj(np.fft.fft2(a)) * FB).real
        )
        sub = C[c - R:c + R + 1, c - R:c + R + 1]
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        py, px = c - R + iy, c - R + ix
        dx = float(ix - R)
        dy = float(iy - R)
        if 0 < px < n - 1:
            dx += _p3(C[py, px - 1], C[py, px], C[py, px + 1])
        if 0 < py < n - 1:
            dy += _p3(C[py - 1, px], C[py, px], C[py + 1, px])
        if np.isfinite(dx) and np.isfinite(dy):
            cand.append((dx, dy))

    # Score each candidate against the local centre of A.
    best = (0.0, 0.0)
    best_score = -10.0
    weights = []
    for s in (8.0, 14.0):
        w = np.exp(-rr / (2.0 * s * s))
        weights.append((w, np.sum(w) + 1e-12))

    for u, v in cand:
        if abs(u) > 10.5 or abs(v) > 10.5:
            continue
        bs = nd.map_coordinates(
            pb, [Y + v, X + u], order=1, mode='nearest'
        )
        sc = 0.0
        for w, sw in weights:
            ma = np.sum(w * pa) / sw
            mb = np.sum(w * bs) / sw
            da = pa - ma
            db = bs - mb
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
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    pa, _ = _prep(A, G)
    pb, _ = _prep(B, G)

    scale = np.percentile(
        np.concatenate([pa.ravel(), pb.ravel()]), 99.7
    ) + 1e-6
    pa /= scale
    pb /= scale

    u0, v0 = _coarse(pa, pb)

    # Central 96x96 working crop, still centred between pixels 63 and 64.
    k0 = 16
    m = 96
    ac = np.array(pa[k0:k0 + m, k0:k0 + m], float, copy=True)
    bc = np.array(pb[k0:k0 + m, k0:k0 + m], float, copy=True)

    Y, X = np.mgrid[:m, :m].astype(float)
    c = (m - 1) / 2.0
    L = 20.0
    sx = (X - c) / L
    sy = (Y - c) / L
    ones = np.ones_like(sx)
    sxx = sx * sx
    sxy = sx * sy
    syy = sy * sy
    basis6 = (ones, sx, sy, sxx, sxy, syy)
    basis3 = (ones, sx, sy)

    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    def field(pv, quad):
        if quad:
            U = sum(pv[k] * basis6[k] for k in range(6))
            V = sum(pv[6 + k] * basis6[k] for k in range(6))
        else:
            U = pv[0] * basis3[0] + pv[1] * basis3[1] + pv[2] * basis3[2]
            V = pv[6] * basis3[0] + pv[7] * basis3[1] + pv[8] * basis3[2]
        return U, V

    def stage(pv, sg, sigw, quad, iters, order):
        if sg > 0.0:
            a = nd.gaussian_filter(ac, sg, mode='nearest')
            b = nd.gaussian_filter(bc, sg, mode='nearest')
        else:
            a = ac
            b = bc

        by_, bx_ = np.gradient(b)
        r2 = (X - c) ** 2 + (Y - c) ** 2
        w0 = np.exp(-r2 / (2.0 * sigw * sigw))
        supp = w0 > 0.03
        amp = max(
            float(np.percentile(a[supp], 99.0)) if np.any(supp) else 1.0,
            float(np.percentile(b[supp], 99.0)) if np.any(supp) else 1.0,
            1e-4,
        )

        def warp_b(pv):
            U, V = field(pv, quad)
            yy = Y + V
            xx = X + U
            bw = nd.map_coordinates(
                b, [yy, xx], order=order, mode='nearest'
            )
            gx = nd.map_coordinates(
                bx_, [yy, xx], order=1, mode='nearest'
            )
            gy = nd.map_coordinates(
                by_, [yy, xx], order=1, mode='nearest'
            )
            valid = (
                (yy >= 0.0) & (yy <= m - 1) &
                (xx >= 0.0) & (xx <= m - 1)
            )
            return bw, gx, gy, valid

        for _ in range(iters):
            bw, gx, gy, valid = warp_b(pv)
            r = bw - a
            sw = w0 * valid
            rms = np.sqrt(
                np.sum(sw * r * r) / (np.sum(sw) + 1e-12)
            )
            sc = max(float(rms), 0.05 * amp, 1e-6)
            cc = 2.0 * sc

            rw = 1.0 / (1.0 + (r / cc) ** 2)
            wf = (sw * rw).ravel()

            if quad:
                cols = [gx * basis6[k] for k in range(6)]
                cols += [gy * basis6[k] for k in range(6)]
                J = np.stack([z.ravel() for z in cols], axis=1)
            else:
                cols = [gx * basis3[k] for k in range(3)]
                cols += [gy * basis3[k] for k in range(3)]
                J = np.stack([z.ravel() for z in cols], axis=1)

            H = J.T @ (J * wf[:, None])
            rhs = J.T @ (wf * r.ravel())
            tr = float(np.trace(H)) + 1e-12
            dim = H.shape[0]
            H += np.eye(dim) * (1e-4 * tr + 1e-9)
            if quad:
                for kk in (3, 4, 5, 9, 10, 11):
                    H[kk, kk] += 0.002 * tr

            try:
                d = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(d)):
                break

            dup = np.zeros(6, dtype=float)
            dvp = np.zeros(6, dtype=float)
            if quad:
                dup[:] = d[:6]
                dvp[:] = d[6:12]
            else:
                dup[:3] = d[:3]
                dvp[:3] = d[3:6]

            dU = sum(dup[k] * basis6[k] for k in range(6))
            dV = sum(dvp[k] * basis6[k] for k in range(6))
            maxd = max(
                float(np.max(np.abs(dU[supp]))),
                float(np.max(np.abs(dV[supp]))),
            )
            if maxd > 1.8 and maxd > 0.0:
                f = 1.8 / maxd
                dup *= f
                dvp *= f
                maxd = 1.8

            old_loss = float(
                np.sum(w0 * valid * np.log1p((r / cc) ** 2))
            )

            accepted = False
            alpha_used = 0.0
            for alpha in (1.0, 0.5, 0.25, 0.125):
                pn = pv.copy()
                if quad:
                    pn[0:6] += alpha * dup
                    pn[6:12] += alpha * dvp
                else:
                    pn[0:3] += alpha * dup[:3]
                    pn[6:9] += alpha * dvp[:3]

                bwn, _, _, validn = warp_b(pn)
                rn = bwn - a
                new_loss = float(
                    np.sum(w0 * validn * np.log1p((rn / cc) ** 2))
                )
                if np.isfinite(new_loss) and new_loss < old_loss - 1e-10:
                    pv = pn
                    accepted = True
                    alpha_used = alpha
                    break

            if not accepted:
                break
            if alpha_used * maxd < 4e-3:
                break
        return pv

    p = stage(p, 1.4, 21.0, False, 6, 3)
    p = stage(p, 0.7, 16.0, False, 6, 3)
    p = stage(p, 0.0, 17.0, True, 7, 3)
    p = stage(p, 0.0, 12.0, True, 6, 3)

    qv = 8.25 / (L * L)
    u = float(p[0] + (p[3] + p[5]) * qv)
    v = float(p[6] + (p[9] + p[11]) * qv)

    if not np.isfinite(u) or not np.isfinite(v):
        u, v = float(u0), float(v0)
    if u * u + v * v > 14.0 * 14.0:
        u, v = float(u0), float(v0)

    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
