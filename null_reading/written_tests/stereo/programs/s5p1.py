import numpy as np

_N = 65
_COLS = np.tile(np.arange(_N, dtype=np.float64), (_N, 1))
_ROWS = np.tile(np.arange(_N, dtype=np.float64)[:, None], (1, _N))
_X = (_COLS - 32.0) / 32.0
_Y = (_ROWS - 32.0) / 32.0
_SPAT = np.exp(-((_ROWS - 32.0) ** 2 + (_COLS - 32.0) ** 2) / (2.0 * 22.0 ** 2))
_SPAT_FLAT = _SPAT.ravel()
_ROW_BASE = (np.arange(_N) * 129).reshape(_N, 1).astype(np.int64)


def _sample_right(rflat, d0, sx, sy):
    q = 64.0 + _COLS - d0 - sx * _X - sy * _Y
    valid = (q >= 0.0) & (q <= 128.0)
    qc = np.clip(q, 0.0, 128.0)
    j0 = np.floor(qc).astype(np.int64)
    j1 = np.minimum(j0 + 1, 128)
    f = qc - j0
    idx0 = _ROW_BASE + j0
    idx1 = _ROW_BASE + j1
    r0 = rflat[idx0]
    r1 = rflat[idx1]
    rw = r0 * (1.0 - f) + r1 * f
    dr = r1 - r0
    return rw, dr, valid


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    rflat = R.ravel()

    # Affine-photometric, spatially weighted coarse correlation.
    sw = _SPAT.sum()
    lm = (_SPAT * L).sum() / sw
    lc = L - lm
    lvar = (_SPAT * lc * lc).sum()

    scores = np.full(61, -2.0, dtype=np.float64)
    for d in range(61):
        rs = R[:, 64 - d:129 - d]
        rm = (_SPAT * rs).sum() / sw
        rc = rs - rm
        rvar = (_SPAT * rc * rc).sum()
        den = lvar * rvar
        if den > 1e-8:
            cov = (_SPAT * lc * rc).sum()
            scores[d] = cov / np.sqrt(den)

    scores = np.nan_to_num(scores, nan=-2.0, posinf=1.0, neginf=-2.0)

    # Select several separated coarse maxima.
    order = np.argsort(-scores)
    cand = []
    for ii in order:
        ii = int(ii)
        if all(abs(ii - c) > 3 for c in cand):
            cand.append(ii)
        if len(cand) >= 3:
            break
    if not cand:
        cand = [30]

    def refine(start):
        params = np.array([float(start), 0.0, 0.0, 1.0, 0.0], dtype=np.float64)

        for it in range(10):
            d0, sx, sy, a, b = params
            rw, dr, valid = _sample_right(rflat, d0, sx, sy)
            model = a * rw + b
            e = L - model

            ev = e[valid]
            if ev.size < 50:
                break
            med = np.median(ev)
            mad = np.median(np.abs(ev - med)) * 1.4826
            scale = float(np.clip(mad, 4.0, 35.0))
            c = float(np.clip(2.5 * scale, 8.0, 45.0))
            robust = 1.0 / (1.0 + (e / c) ** 2)
            w = _SPAT * robust * valid.astype(np.float64)

            j_d0 = -a * dr
            J = np.empty((_N * _N, 5), dtype=np.float64)
            J[:, 0] = j_d0.ravel()
            J[:, 1] = (j_d0 * _X).ravel()
            J[:, 2] = (j_d0 * _Y).ravel()
            J[:, 3] = rw.ravel()
            J[:, 4] = 1.0

            wf = w.ravel()
            ef = e.ravel()
            Aw = J * wf[:, None]
            A = J.T @ Aw
            rhs = J.T @ (wf * ef)

            dg = np.diag(A).copy()
            A += np.diag(1e-3 * dg + 1e-3)

            try:
                delta = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(A, rhs, rcond=None)[0]

            delta[0] = np.clip(delta[0], -8.0, 8.0)
            delta[1] = np.clip(delta[1], -8.0, 8.0)
            delta[2] = np.clip(delta[2], -8.0, 8.0)
            delta[3] = np.clip(delta[3], -0.35, 0.35)
            delta[4] = np.clip(delta[4], -35.0, 35.0)

            params += delta
            params[0] = np.clip(params[0], 0.0, 60.0)
            params[1] = np.clip(params[1], -30.0, 30.0)
            params[2] = np.clip(params[2], -30.0, 30.0)
            params[3] = np.clip(params[3], 0.2, 5.0)
            params[4] = np.clip(params[4], -120.0, 120.0)

            if (abs(delta[0]) < 0.005 and
                    abs(delta[1]) < 0.005 and
                    abs(delta[2]) < 0.005):
                break

        return params

    def objective(params):
        d0, sx, sy, a, b = params
        rw, _, valid = _sample_right(rflat, d0, sx, sy)
        e = L - (a * rw + b)
        c = 12.0
        term = np.log1p((e / c) ** 2)
        vw = _SPAT * valid
        denom = vw.sum()
        if denom <= 1e-9:
            return 1e9
        val = (vw * term).sum() / denom
        val += 0.05 * (1.0 - denom / _SPAT.sum())
        return float(val)

    best_p = None
    best_obj = 1e30
    for st in cand:
        p = refine(st)
        obj = objective(p) - 0.02 * scores[max(0, min(60, st))]
        if obj < best_obj:
            best_obj = obj
            best_p = p

    if best_p is None:
        return 0.0
    return float(np.clip(best_p[0], 0.0, 60.0))
