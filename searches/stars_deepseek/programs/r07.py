import numpy as np

H = 5
NBOX = 2 * H + 1
NN = NBOX * NBOX

_y, _x = np.mgrid[-H:H + 1, -H:H + 1].astype(float)
_u = _x.ravel() / (H + 0.5)
_v = _y.ravel() / (H + 0.5)
_BG = np.column_stack([np.ones(NN), _u, _v])


def _wls(A, y, w):
    sw = np.sqrt(np.maximum(w, 1e-12))
    return np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]


def estimate(S, P, sd):
    S = np.asarray(S, float)
    P = np.asarray(P, float)
    sd = float(sd) if sd > 0 else 1e-12

    y = S[24 - H:25 + H, 24 - H:25 + H].ravel()
    p = P[12 - H:13 + H, 12 - H:13 + H].ravel()

    # Central profile plus a local plane: constant, x-gradient, y-gradient.
    A = np.column_stack([p, _BG])

    # Initial ordinary fit, then bounded-influence Huber iterations.
    w = np.ones(NN)
    beta = _wls(A, y, w)

    for it in range(15):
        f = float(beta[0])
        bg = _BG @ beta[1:]
        model = f * p + bg
        r = y - model

        med = np.median(r)
        mad = 1.4826 * np.median(np.abs(r - med))
        sc = max(sd, float(mad) + 1e-30)

        # PSF model error grows with the local stellar signal, so small
        # profile mismatches in the bright core are not treated as outliers.
        sig = np.sqrt(sc * sc + (0.04 * abs(f) * np.abs(p)) ** 2)
        u = np.abs(r) / (sig + 1e-30)

        if it < 8:
            # Huber: protects the starting point from very bright neighbours.
            w = np.minimum(1.0, 1.345 / np.maximum(u, 1e-12))
        else:
            # Tukey redescending: compact residual neighbour light gets zero weight.
            uc = 4.685
            z = np.clip(1.0 - (u / uc) ** 2, 0.0, None)
            wt = z * z
            if np.count_nonzero(wt > 1e-8) < 20:
                wt = np.minimum(1.0, 1.345 / np.maximum(u, 1e-12))
            w = wt

        beta = _wls(A, y, w)

    f = float(beta[0])
    if not np.isfinite(f) or f < 0.0:
        f = 0.0
    return f
