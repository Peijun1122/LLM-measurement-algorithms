import numpy as np
from scipy.ndimage import uniform_filter


def _census(img):
    img = np.asarray(img, dtype=np.float64)
    h, w = img.shape
    padded = np.pad(img, ((2, 2), (2, 2)), mode='edge')
    base = padded[2:2 + h, 2:2 + w]
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),           (0, 1),
               (1, -1),  (1, 0),  (1, 1)]
    code = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        neigh = padded[2 + dy:2 + dy + h, 2 + dx:2 + dx + w]
        code |= ((neigh >= base).astype(np.uint8) << np.uint8(bit))
    return code


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    n = L.shape[0]

    # 8-neighbour census transform.
    cL = _census(L)
    cR = _census(R)

    # Popcount lookup for the 8-bit descriptors.
    pop = np.array([bin(i).count('1') for i in range(256)], dtype=np.float32)

    # Raw matching cost for all candidate disparities.
    nd = 61
    cost = np.empty((nd, n, n), dtype=np.float32)
    for d in range(nd):
        cr = cR[:, 64 - d:129 - d]
        cost[d] = pop[np.bitwise_xor(cL, cr)]

    # Small-window cost aggregation, keeps local disparity changes.
    agg = uniform_filter(cost, size=(1, 5, 5), mode='nearest')

    # Winner-take-all and parabolic subpixel refinement.
    dmap = np.argmin(agg, axis=0)
    yy, xx = np.indices((n, n))
    c0 = agg[dmap, yy, xx]
    dm = np.clip(dmap - 1, 0, nd - 1)
    dp = np.clip(dmap + 1, 0, nd - 1)
    cm = agg[dm, yy, xx]
    cp = agg[dp, yy, xx]

    denom = cm - 2.0 * c0 + cp
    offset = np.zeros((n, n), dtype=np.float64)
    good = (dmap > 0) & (dmap < nd - 1) & (denom > 1e-4)
    offset[good] = (0.5 * (cm[good] - cp[good]) / denom[good])
    offset = np.clip(offset, -0.6, 0.6)

    dsub = dmap.astype(np.float64) + offset

    # Confidence: good census agreement and a locally sharp minimum.
    curvature = np.clip((denom + 0.1) / 1.0, 0.05, 2.0)
    conf = np.exp(-c0 / 2.5) * curvature
    valid = (dmap > 1) & (dmap < nd - 2) & (c0 < 4.5)
    conf = np.where(valid, conf, 0.0)

    # Local coordinates centred on the point of interest.
    cx = (xx.astype(np.float64) - 32.0) / 32.0
    cy = (yy.astype(np.float64) - 32.0) / 32.0
    r2 = (xx - 32.0) ** 2 + (yy - 32.0) ** 2
    spatial = np.exp(-r2 / (2.0 * 13.0 ** 2))

    w0 = conf * spatial
    total = w0.sum()
    if total <= 1e-12:
        return float(np.clip(dsub[32, 32], 0.0, 60.0))

    X = np.stack([
        np.ones(n * n, dtype=np.float64),
        cx.ravel(),
        cy.ravel()
    ], axis=1)
    yv = dsub.ravel()
    w = w0.ravel()

    # Robust locally weighted plane: d = b0 + b1*x + b2*y.
    beta = np.zeros(3, dtype=np.float64)
    c_scale = np.array([4.0, 3.0, 2.2, 1.6, 1.3, 1.1, 1.0, 0.9])

    for cval in c_scale:
        A = X.T @ (w[:, None] * X)
        rhs = X.T @ (w * yv)
        A += np.diag([1e-9, 1e-8, 1e-8])
        try:
            beta = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(A, rhs, rcond=None)[0]

        pred = X @ beta
        res = yv - pred
        rw = 1.0 / (1.0 + (res / cval) ** 2)
        w = w0.ravel() * rw

        if w.sum() <= 1e-15:
            break

    # The fitted value at local coordinate (0, 0).
    result = beta[0]
    if not np.isfinite(result) or result < -5.0 or result > 65.0:
        result = dsub[32, 32]

    return float(np.clip(result, 0.0, 60.0))
