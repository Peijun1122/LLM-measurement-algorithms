import numpy as np
from scipy import ndimage as nd


def _peak_offset(l, c, r):
    d = l - 2.0 * c + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _detect(img, max_n=1100):
    s = nd.gaussian_filter(img, 0.55, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-10:
        return np.zeros((0, 2)), np.zeros(0)
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > med + 2.65 * mad)
    mask[:2, :] = False
    mask[-2:, :] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2)), np.zeros(0)
    vals = s[ys, xs]
    if ys.size > max_n:
        idx = np.argpartition(vals, -max_n)[-max_n:]
        ys, xs, vals = ys[idx], xs[idx], vals[idx]
    dx = np.array([_peak_offset(s[y, x - 1], s[y, x], s[y, x + 1])
                   for y, x in zip(ys, xs)])
    dy = np.array([_peak_offset(s[y - 1, x], s[y, x], s[y + 1, x])
                   for y, x in zip(ys, xs)])
    pos = np.column_stack((ys + dy, xs + dx))
    amp = (vals - med) / mad
    return pos, amp


def _patch_shift(P, R, half, m):
    w = 2 * half + 1
    Pp = P - P.mean()
    sp = float(np.sqrt(np.sum(Pp * Pp))) + 1e-12
    V = np.lib.stride_tricks.sliding_window_view(R, (w, w))
    V = V.reshape(-1, w * w)
    V = V - V.mean(axis=1, keepdims=True)
    num = V @ Pp.ravel()
    den = sp * np.sqrt(np.einsum('ij,ij->i', V, V)) + 1e-12
    S = (num / den).reshape(2 * m + 1, 2 * m + 1)
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    q = float(S[j, i])
    if 0 < j < 2 * m:
        sy = _peak_offset(S[j - 1, i], S[j, i], S[j + 1, i])
    else:
        sy = 0.0
    if 0 < i < 2 * m:
        sx = _peak_offset(S[j, i - 1], S[j, i], S[j, i + 1])
    else:
        sx = 0.0
    return (i - m) + sx, (j - m) + sy, q


def _eval_field(node_axis, field, yy, xx):
    step = float(node_axis[1] - node_axis[0])
    iy = (np.asarray(yy) - node_axis[0]) / step
    ix = (np.asarray(xx) - node_axis[0]) / step
    return nd.map_coordinates(field, [iy, ix], order=1, mode='nearest')


def _update_nodes(nodes, oldU, oldV, px, py, du, dv, conf, sigma, lam=0.45):
    nx, ny = np.meshgrid(nodes, nodes)
    px = np.asarray(px)
    py = np.asarray(py)
    dx2 = (nx.ravel()[:, None] - px[None, :]) ** 2
    dy2 = (ny.ravel()[:, None] - py[None, :]) ** 2
    W = np.exp(-(dx2 + dy2) / (2.0 * sigma * sigma)) * conf[None, :]
    S = W.sum(axis=1)
    su = W @ np.asarray(du)
    sv = W @ np.asarray(dv)
    ofu = oldU.ravel()
    ofv = oldV.ravel()
    U = ((su + lam * ofu) / (S + lam)).reshape(len(nodes), len(nodes))
    V = ((sv + lam * ofv) / (S + lam)).reshape(len(nodes), len(nodes))
    U = nd.gaussian_filter(U, 0.35, mode='nearest')
    V = nd.gaussian_filter(V, 0.35, mode='nearest')
    return U, V


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    n, m = A.shape

    # Camera-side background removed; only tracers and slow residuals remain.
    a = A - G
    b = B - G
    a = a - nd.gaussian_filter(a, 8.0, mode='nearest')
    b = b - nd.gaussian_filter(b, 8.0, mode='nearest')
    a = a - np.median(a)
    b = b - np.median(b)

    pa, aa = _detect(a)
    pb, ab = _detect(b)

    # One wide patch-correlation pass gives the initial field for tracking.
    coarse_axis = np.array([22.0, 50.0, 78.0, 106.0])
    half, search = 12, 8
    w = 2 * half + 1
    Tu = np.zeros((4, 4))
    Tv = np.zeros((4, 4))
    Q = np.zeros((4, 4))
    for j, cy in enumerate(coarse_axis.astype(int)):
        for i, cx in enumerate(coarse_axis.astype(int)):
            y0, x0 = cy - half, cx - half
            P = a[y0:y0 + w, x0:x0 + w]
            R = b[y0 - search:y0 + w + search,
                  x0 - search:x0 + w + search]
            if P.size == w * w and R.shape[0] == w + 2 * search:
                uu, vv, qq = _patch_shift(P, R, half, search)
                Tu[j, i], Tv[j, i], Q[j, i] = uu, vv, qq
    good = Q > 0.05
    if np.any(good):
        gu = float(np.average(Tu[good], weights=np.maximum(Q[good], 0.0) ** 2))
        gv = float(np.average(Tv[good], weights=np.maximum(Q[good], 0.0) ** 2))
    else:
        gu, gv = 0.0, 0.0
    W = np.maximum(Q - 0.03, 0.0) ** 2
    sw = nd.gaussian_filter(W, 0.75, mode='nearest')
    Uc = nd.gaussian_filter(Tu * W, 0.75, mode='nearest') / (sw + 1e-9)
    Vc = nd.gaussian_filter(Tv * W, 0.75, mode='nearest') / (sw + 1e-9)
    weak = sw < 0.05 * (sw.max() + 1e-12)
    Uc[weak] = gu
    Vc[weak] = gv

    if pa.shape[0] == 0 or pb.shape[0] == 0:
        u0 = _eval_field(coarse_axis, Uc, 63.5, 63.5)
        v0 = _eval_field(coarse_axis, Vc, 63.5, 63.5)
        return float(np.clip(u0, -9, 9)), float(np.clip(v0, -9, 9))

    # Tracking field on a finer regular node lattice.
    nodes = np.linspace(10.0, 118.0, 7)
    gy, gx = np.meshgrid(nodes, nodes)
    nodeU = _eval_field(coarse_axis, Uc, gy, gx)
    nodeV = _eval_field(coarse_axis, Vc, gy, gx)

    ay, ax = pa[:, 0], pa[:, 1]
    by_, bx_ = pb[:, 0], pb[:, 1]
    final = None

    for radius, sig in ((5.5, 20.0), (3.2, 14.0), (2.2, 9.5)):
        Ua = _eval_field(nodes, nodeU, ay, ax)
        Va = _eval_field(nodes, nodeV, ay, ax)
        py_pred = ay + Va
        px_pred = ax + Ua

        # Mutual nearest neighbours in B under the predicted local flow.
        dy = py_pred[:, None] - by_[None, :]
        dx = px_pred[:, None] - bx_[None, :]
        D2 = dx * dx + dy * dy
        jb = np.argmin(D2, axis=1)
        ia_rows = np.arange(pa.shape[0])
        dmin = np.sqrt(D2[ia_rows, jb])
        ib = np.argmin(D2, axis=0)
        mutual = (ib[jb] == ia_rows)
        ok = mutual & (dmin < radius) & (dmin > 0.0)
        ai = np.nonzero(ok)[0]
        if ai.size < 6:
            continue
        bj = jb[ai]
        du = bx_[bj] - ax[ai]
        dv = by_[bj] - ay[ai]
        conf = np.exp(-0.5 * (dmin[ai] / (0.62 * radius)) ** 2)
        ratio = np.log((aa[ai] + 2.0) / (ab[bj] + 2.0))
        conf *= np.exp(-0.18 * ratio * ratio)

        nodeU, nodeV = _update_nodes(
            nodes, nodeU, nodeV, ax[ai], ay[ai], du, dv, conf, sig
        )

        # Reject assignments inconsistent with the updated coherent field.
        U1 = _eval_field(nodes, nodeU, ay[ai], ax[ai])
        V1 = _eval_field(nodes, nodeV, ay[ai], ax[ai])
        ru = du - U1
        rv = dv - V1
        rm = np.sqrt(ru * ru + rv * rv)
        med = float(np.median(rm))
        lim = max(0.85, 3.0 * med + 0.25)
        keep = rm <= lim
        if np.sum(keep) >= 6:
            ai, bj = ai[keep], bj[keep]
            du, dv = du[keep], dv[keep]
            conf = conf[keep]
            nodeU, nodeV = _update_nodes(
                nodes, nodeU, nodeV, ax[ai], ay[ai], du, dv, conf, sig, 0.30
            )
        final = (ai, du, dv, conf)

    if final is None or final[0].size < 5:
        u0 = _eval_field(nodes, nodeU, 63.5, 63.5)
        v0 = _eval_field(nodes, nodeV, 63.5, 63.5)
        return float(np.clip(u0, -9, 9)), float(np.clip(v0, -9, 9))

    ai, du, dv, conf = final
    # Remove any residual gross outliers relative to the coherent tracking field.
    Uf = _eval_field(nodes, nodeU, ay[ai], ax[ai])
    Vf = _eval_field(nodes, nodeV, ay[ai], ax[ai])
    rm = np.hypot(du - Uf, dv - Vf)
    med = float(np.median(rm))
    keep = rm <= max(1.0, 3.2 * med + 0.25)
    if np.sum(keep) >= 8:
        ai, du, dv, conf = ai[keep], du[keep], dv[keep], conf[keep]

    cx = 63.5
    x = ax[ai] - cx
    y = ay[ai] - cx
    r2 = x * x + y * y

    # Choose the narrowest context that still has enough independent particles.
    sigma = 10.0
    wsp = None
    for s0 in (10.0, 14.0, 20.0, 28.0, 38.0):
        wsp = np.exp(-r2 / (2.0 * s0 * s0)) * conf
        neff = (wsp.sum() ** 2) / (np.sum(wsp * wsp) + 1e-12)
        sigma = s0
        if neff >= 26.0:
            break

    X = x / 20.0
    Y = y / 20.0
    neff = (wsp.sum() ** 2) / (np.sum(wsp * wsp) + 1e-12)

    if neff >= 42.0 and ai.size >= 30:
        J = np.column_stack((np.ones_like(X), X, Y, X * X, X * Y, Y * Y))
        quadratic = True
    elif ai.size >= 8:
        J = np.column_stack((np.ones_like(X), X, Y))
        quadratic = False
    else:
        s = float(wsp.sum()) + 1e-12
        um = float(np.sum(wsp * du) / s)
        vm = float(np.sum(wsp * dv) / s)
        return float(np.clip(um, -9, 9)), float(np.clip(vm, -9, 9))

    wfit = wsp.copy()
    cu = np.zeros(J.shape[1])
    cv = np.zeros(J.shape[1])
    for it in range(3):
        H = J.T @ (J * wfit[:, None])
        H += np.eye(H.shape[0]) * (1e-7 * np.trace(H) / H.shape[0] + 1e-12)
        cu = np.linalg.solve(H, J.T @ (wfit * du))
        cv = np.linalg.solve(H, J.T @ (wfit * dv))
        ru = du - J @ cu
        rv = dv - J @ cv
        rr = np.sqrt(ru * ru + rv * rv)
        sc = float(np.median(rr)) + 0.12
        rob = 1.0 / (1.0 + (rr / (2.6 * sc)) ** 2)
        wfit = wsp * rob

    if quadratic:
        c2 = 8.25 / 400.0
        um = float(cu[0] + (cu[3] + cu[5]) * c2)
        vm = float(cv[0] + (cv[3] + cv[5]) * c2)
    else:
        um = float(cu[0])
        vm = float(cv[0])

    return float(np.clip(um, -9.0, 9.0)), float(np.clip(vm, -9.0, 9.0))
