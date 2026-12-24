"""One-sided robust local profile regression without explicit neighbour subtraction."""
import numpy as np

C0 = 24
H = 5
ALPHA = 0.05          # fractional model uncertainty / crowding noise
POS_K = 1.5           # positive residual clipping scale (in sigma)
NEG_START = 4.0       # start downweighting only very negative residuals
WEIGHT_FLOOR = 1e-4
ITER = 7
CACHE = {}


def _basis(P):
    key = P.tobytes()
    if key in CACHE:
        return CACHE[key]
    if len(CACHE) > 4:
        CACHE.clear()

    # The stamp centre (24,24) corresponds to P[12,12].  The judged box is 11x11.
    sl = (slice(12 - H, 13 + H), slice(12 - H, 13 + H))
    p0 = np.asarray(P, float)[sl].ravel()
    gy, gx = np.gradient(np.asarray(P, float))
    px = gx[sl].ravel()
    py = gy[sl].ravel()

    yy, xx = np.mgrid[C0 - H:C0 + H + 1, C0 - H:C0 + H + 1]
    x = xx.ravel().astype(float)
    y = yy.ravel().astype(float)
    u = (x - C0) / float(H)
    v = (y - C0) / float(H)

    # Profile, sub-pixel shift derivatives, and a plane for the smooth cluster glow.
    A = np.c_[p0, px, py, np.ones_like(x), u, v]
    CACHE[key] = A
    return A


def estimate(S, P, sd):
    S = np.asarray(S, float)
    sd = max(float(sd), 1e-12)

    A = _basis(P)
    d = S[C0 - H:C0 + H + 1, C0 - H:C0 + H + 1].ravel()

    # Initial unweighted solution.
    sol = np.linalg.lstsq(A, d, rcond=None)[0]

    # One-sided redescending IRLS:
    #  - large positive residuals are likely unresolved neighbours -> ignore;
    #  - negative residuals mean the model is too bright -> keep penalising them.
    for _ in range(ITER):
        model = A @ sol
        r = d - model
        var = sd * sd + (ALPHA * np.maximum(model, 0.0)) ** 2
        var = np.maximum(var, 1e-30)
        z = r / np.sqrt(var)

        rob = np.ones_like(z)

        pos = z > 0.0
        if np.any(pos):
            t = z[pos] / POS_K
            rob[pos] = 1.0 / (1.0 + t ** 4)

        neg = z < 0.0
        if np.any(neg):
            a = -z[neg]
            t = np.maximum(a - NEG_START, 0.0) / 2.0
            rob[neg] = 1.0 / (1.0 + t ** 4)

        rob = np.maximum(rob, WEIGHT_FLOOR)
        w = rob / var
        sw = np.sqrt(w)
        sol = np.linalg.lstsq(A * sw[:, None], d * sw, rcond=None)[0]

    f = float(sol[0])
    if f <= 0.0:
        return 0.0

    # Approximate uncertainty of the profile amplitude from the final weighted system.
    model = A @ sol
    r = d - model
    var = np.maximum(sd * sd + (ALPHA * np.maximum(model, 0.0)) ** 2, 1e-30)
    z = r / np.sqrt(var)
    rob = np.ones_like(z)
    pos = z > 0.0
    if np.any(pos):
        t = z[pos] / POS_K
        rob[pos] = 1.0 / (1.0 + t ** 4)
    neg = z < 0.0
    if np.any(neg):
        a = -z[neg]
        t = np.maximum(a - NEG_START, 0.0) / 2.0
        rob[neg] = 1.0 / (1.0 + t ** 4)
    rob = np.maximum(rob, WEIGHT_FLOOR)
    w = rob / var
    Aw = A * np.sqrt(w)[:, None]
    try:
        cov = np.linalg.pinv(Aw.T @ Aw)
        sig = float(np.sqrt(max(cov[0, 0], 1e-30)))
        chi2 = float(np.sum(w * r * r) / max(d.size - A.shape[1], 1))
        sig *= np.sqrt(max(1.0, chi2))
    except Exception:
        sig = float(sd / max(np.sqrt(np.sum(A[:, 0] ** 2)), 1e-12))

    # Evidence-based suppression for very weak central detections.
    zf = f / max(sig, 1e-30)
    shrink = 1.0 - np.exp(-(zf / 1.6) ** 2)
    return float(max(f * shrink, 0.0))
