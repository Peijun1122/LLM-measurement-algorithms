import numpy as np
from scipy import ndimage as nd


def _axis_off(l, c, r):
    if not (np.isfinite(l) and np.isfinite(c) and np.isfinite(r)):
        return 0.0
    if l > 1e-8 and c > 1e-8 and r > 1e-8:
        ql, qc, qr = np.log(l), np.log(c), np.log(r)
    else:
        ql, qc, qr = l, c, r
    den = ql - 2.0 * qc + qr
    if den >= -1e-10 or not np.isfinite(den):
        return 0.0
    o = 0.5 * (ql - qr) / den
    if not np.isfinite(o):
        return 0.0
    return float(np.clip(o, -0.6, 0.6))


def _peak(C, R=10):
    n = C.shape[0]
    z = n // 2
    S = C[z - R:z + R + 1, z - R:z + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    ox = _axis_off(S[j, i - 1], S[j, i], S[j, i + 1])
    oy = _axis_off(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(i - R + ox), float(j - R + oy)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    sa = A - G
    sb = B - G
    a = nd.gaussian_filter(sa, 0.75) - nd.gaussian_filter(sa, 4.0)
    b = nd.gaussian_filter(sb, 0.75) - nd.gaussian_filter(sb, 4.0)

    Yf, Xf = np.mgrid[:n, :n].astype(float)
    cfull = (n - 1) / 2.0
    r2f = (Xf - cfull) ** 2 + (Yf - cfull) ** 2

    # Centre-weighted phase correlation, several spectral regularisations.
    wp = np.exp(-r2f / (2.0 * 14.0 ** 2))
    swp = float(wp.sum()) + 1e-12
    aw = wp * (a - float((wp * a).sum() / swp))
    bw0 = b - float(b.mean())
    P = np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw0)
    mag = np.abs(P)
    mm = float(mag.mean()) + 1e-15

    cands = [(0.0, 0.0)]
    for reg in (0.02, 0.15, 0.8, 25.0):
        C = np.fft.fftshift(np.fft.ifft2(P / (mag + reg * mm)).real)
        uu, vv = _peak(C, 10)
        cands.append((float(np.clip(uu, -9.5, 9.5)),
                      float(np.clip(vv, -9.5, 9.5))))

    # Pick the best phase candidate with a compact, central weighted ZNCC.
    k0 = 32
    n0 = 64
    Ys, Xs = np.mgrid[k0:k0 + n0, k0:k0 + n0].astype(float)
    r2s = (Xs - cfull) ** 2 + (Ys - cfull) ** 2
    ws = np.exp(-r2s / (2.0 * 11.0 ** 2))
    wsf = ws.ravel()
    sws = float(wsf.sum()) + 1e-12
    afs = a[k0:k0 + n0, k0:k0 + n0].ravel()
    das = afs - float(np.dot(wsf, afs) / sws)
    vas = float(np.dot(wsf, das * das)) + 1e-12

    best_score = -2.0
    u_init, v_init = 0.0, 0.0
    for uu, vv in cands:
        bwf = nd.map_coordinates(
            b, [Ys + vv, Xs + uu], order=1, mode='nearest'
        ).ravel()
        dbs = bwf - float(np.dot(wsf, bwf) / sws)
        vbs = float(np.dot(wsf, dbs * dbs))
        if vbs > 1e-14:
            ss = float(np.dot(wsf, das * dbs)) / np.sqrt(vas * vbs + 1e-18)
        else:
            ss = -2.0
        if np.isfinite(ss) and ss > best_score:
            best_score = ss
            u_init, v_init = uu, vv

    b_spl = nd.spline_filter(b, order=3, mode='nearest')

    def fit_aperture(sigma, start_u, start_v):
        R = int(np.ceil(3.2 * sigma))
        R = int(np.clip(R, 17, 52))
        k = 64 - R
        ke = 64 + R
        Y, X = np.mgrid[k:ke, k:ke].astype(float)
        r2 = (X - cfull) ** 2 + (Y - cfull) ** 2
        w = np.exp(-r2 / (2.0 * sigma * sigma))
        sw = float(w.sum()) + 1e-12
        ac = a[k:ke, k:ke]

        def evaluate(uu, vv):
            bw = nd.map_coordinates(
                b_spl, [Y + vv, X + uu], order=3, mode='nearest',
                prefilter=False
            )
            ma = float((w * ac).sum() / sw)
            mb = float((w * bw).sum() / sw)
            da = ac - ma
            db = bw - mb
            va = float((w * da * da).sum())
            vb = float((w * db * db).sum())
            if va <= 1e-14 or vb <= 1e-14:
                return -2.0, bw, da, db, va, vb
            sc = float((w * da * db).sum()) / np.sqrt(va * vb + 1e-18)
            if not np.isfinite(sc):
                sc = -2.0
            return sc, bw, da, db, va, vb

        u = float(np.clip(start_u, -9.5, 9.5))
        v = float(np.clip(start_v, -9.5, 9.5))
        score, bw, da, db, va, vb = evaluate(u, v)

        for _ in range(5):
            if vb <= 1e-14 or not np.isfinite(score):
                break
            gain = float((w * da * db).sum()) / (vb + 1e-15)
            if not np.isfinite(gain) or gain <= 0.02:
                break
            gain = float(np.clip(gain, 0.05, 12.0))

            gg = np.gradient(bw)
            gx = (gain * gg[1]).ravel()
            gy = (gain * gg[0]).ravel()

            r = gain * db - da
            rf = r.ravel()
            sc_noise = np.sqrt(float((w * r * r).sum()) / sw) + 1e-9
            wt = (w / (1.0 + (r / (2.5 * sc_noise)) ** 2)).ravel()

            hxx = float(np.dot(wt, gx * gx)) + 1e-10
            hxy = float(np.dot(wt, gx * gy))
            hyy = float(np.dot(wt, gy * gy)) + 1e-10
            rx = -float(np.dot(wt, gx * rf))
            ry = -float(np.dot(wt, gy * rf))
            trh = hxx + hyy
            H = np.array([[hxx + 1e-7 * trh, hxy],
                          [hxy, hyy + 1e-7 * trh]])
            try:
                step = np.linalg.solve(H, np.array([rx, ry]))
            except np.linalg.LinAlgError:
                break
            du, dv = float(step[0]), float(step[1])
            if not (np.isfinite(du) and np.isfinite(dv)):
                break
            st = np.hypot(du, dv)
            if st > 0.70:
                du *= 0.70 / st
                dv *= 0.70 / st

            accepted = False
            for shrink in (1.0, 0.45, 0.18):
                nu = float(np.clip(u + shrink * du, -9.5, 9.5))
                nv = float(np.clip(v + shrink * dv, -9.5, 9.5))
                nsc, nbw, nda, ndb, nva, nvb = evaluate(nu, nv)
                if nsc + 1e-7 >= score:
                    u, v = nu, nv
                    score, bw, da, db, va, vb = nsc, nbw, nda, ndb, nva, nvb
                    accepted = True
                    break
            if not accepted:
                break
            if abs(du) + abs(dv) < 1.5e-3:
                break

        # Estimate the standard error of this aperture's shift.
        se = 9.0
        if vb > 1e-14 and np.isfinite(score):
            gain = float((w * da * db).sum()) / (vb + 1e-15)
            gain = float(np.clip(gain, 0.05, 12.0)) if gain > 0 else 1.0
            gg = np.gradient(bw)
            gx = (gain * gg[1]).ravel()
            gy = (gain * gg[0]).ravel()
            r = gain * db - da
            rf = r.ravel()
            sc_noise = np.sqrt(float((w * r * r).sum()) / sw) + 1e-9
            wt = (w / (1.0 + (r / (2.5 * sc_noise)) ** 2)).ravel()
            hxx = float(np.dot(wt, gx * gx))
            hxy = float(np.dot(wt, gx * gy))
            hyy = float(np.dot(wt, gy * gy))
            swt = float(wt.sum()) + 1e-12
            s2 = float(np.dot(wt, rf * rf)) / swt
            det = hxx * hyy - hxy * hxy
            if det > 1e-16 and np.isfinite(det):
                inv00 = hyy / det
                inv11 = hxx / det
                se = float(np.sqrt(max(s2 * (inv00 + inv11), 0.0)))
            if not np.isfinite(se):
                se = 9.0

        return float(u), float(v), float(score), float(se)

    # Wide-to-narrow aperture sequence; each narrower fit starts from the
    # previous wider, more robust estimate.
    sigmas = (15.0, 11.0, 8.0, 6.0)
    results = []
    u_prev, v_prev = u_init, v_init
    for sg in sigmas:
        uu, vv, sc, se = fit_aperture(sg, u_prev, v_prev)
        results.append((sg, uu, vv, sc, se))
        u_prev, v_prev = uu, vv

    base_score = results[0][3]

    # Use the narrowest aperture that still has clear particle support and
    # acceptable shift uncertainty. Otherwise retain wider context.
    chosen = results[0]
    for res in reversed(results[1:]):
        sg, uu, vv, sc, se = res
        score_ok = (sc > 0.24) and (sc >= base_score - 0.10)
        se_ok = se <= 0.18
        if score_ok and se_ok:
            chosen = res
            break

    _, uf, vf, _, _ = chosen
    if not (np.isfinite(uf) and np.isfinite(vf)):
        uf, vf = u_init, v_init
    return float(np.clip(uf, -9.5, 9.5)), float(np.clip(vf, -9.5, 9.5))
