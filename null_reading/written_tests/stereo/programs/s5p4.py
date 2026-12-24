import numpy as np

_ND = 61


def _transition(prev, p1, p2):
    m = prev.min(axis=0)
    best = prev.copy()
    best[1:] = np.minimum(best[1:], prev[:-1] + p1)
    best[:-1] = np.minimum(best[:-1], prev[1:] + p1)
    best = np.minimum(best, m[None, :] + p2)
    return best - m[None, :]


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    ml, mr = L.mean(), R.mean()
    sl = L.std() + 1e-6
    sr = R.std() + 1e-6
    Ln = (L - ml) / sl
    Rn = (R - mr) / sr * sl

    n = L.shape[0]
    tau = 25.0

    C = np.empty((_ND, n, n), dtype=np.float32)
    for d in range(_ND):
        Rs = Rn[:, 64 - d:129 - d]
        C[d] = np.minimum(np.abs(Ln - Rs), tau).astype(np.float32)

    S = np.zeros_like(C)
    P1, P2 = 6.0, 20.0

    for direction in (1, -1):
        xs = range(n) if direction == 1 else range(n - 1, -1, -1)
        prev = None
        for x in xs:
            cur = C[:, :, x]
            if prev is None:
                lp = cur
            else:
                lp = cur + _transition(prev, P1, P2)
            prev = lp
            S[:, :, x] += lp

    for direction in (1, -1):
        ys = range(n) if direction == 1 else range(n - 1, -1, -1)
        prev = None
        for y in ys:
            cur = C[:, y, :]
            if prev is None:
                lp = cur
            else:
                lp = cur + _transition(prev, P1, P2)
            prev = lp
            S[:, y, :] += lp

    best = np.argmin(S, axis=0)
    yy, xx = np.indices((n, n))
    c0 = S[best, yy, xx]
    dm = np.clip(best - 1, 0, _ND - 1)
    dp = np.clip(best + 1, 0, _ND - 1)
    cm = S[dm, yy, xx]
    cp = S[dp, yy, xx]

    den = cm - 2.0 * c0 + cp
    off = np.zeros((n, n), dtype=np.float64)
    ok = (best > 0) & (best < _ND - 1) & (den > 1e-5)
    off[ok] = 0.5 * (cm[ok] - cp[ok]) / den[ok]
    off = np.clip(off, -0.75, 0.75)
    dsub = best.astype(np.float64) + off

    # Mask of disparities far from the winner, aligned with S's (d, y, x) axes.
    far = np.ones((_ND, n, n), dtype=bool)
    for k in (-3, -2, -1, 0, 1, 2, 3):
        idx = np.clip(best + k, 0, _ND - 1)
        far[idx, yy, xx] = False
    Smasked = np.where(far, S, np.inf)
    second = Smasked.min(axis=0)
    margin = second - c0
    conf = np.clip(margin / 18.0, 0.0, 1.0) * np.clip(den / (2.5 + 1e-6), 0.0, 1.0)
    conf = np.where(np.isfinite(conf), conf, 0.0)

    if conf.sum() < 1e-9:
        conf = np.ones((n, n), dtype=np.float64)

    cx = (xx.astype(np.float64) - 32.0) / 32.0
    cy = (yy.astype(np.float64) - 32.0) / 32.0
    r2 = (xx - 32.0) ** 2 + (yy - 32.0) ** 2
    spatial = np.exp(-r2.astype(np.float64) / (2.0 * 7.0 ** 2))

    w0 = (conf * spatial).ravel()
    X = np.stack([np.ones(n * n), cx.ravel(), cy.ravel()], axis=1)
    yv = dsub.ravel()

    beta = np.array([float(np.median(dsub[32, 32])), 0.0, 0.0])
    w = w0.copy()
    for scale in (5.0, 3.0, 2.0, 1.4, 1.0):
        A = X.T @ (w[:, None] * X)
        rhs = X.T @ (w * yv)
        A += np.diag([1e-9, 1e-7, 1e-7])
        try:
            beta = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(A, rhs, rcond=None)[0]
        res = yv - X @ beta
        w = w0 / (1.0 + (res / scale) ** 2)
        if w.sum() < 1e-12:
            w = w0.copy()
            break

    val = float(beta[0])
    if not np.isfinite(val) or val < -6.0 or val > 66.0:
        sel = (r2 <= 25)
        val = float(np.median(dsub[sel]))
    return float(np.clip(val, 0.0, 60.0))
