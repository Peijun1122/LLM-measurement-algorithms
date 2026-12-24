# verifier.py
import numpy as np

_H, _W, _OL, _OR = 65, 209, 104, 40
_KLIM = 40                      # largest right-image shift used


def _as1(x):
    return float(np.asarray(x, float).reshape(-1)[0])


def _copy(r):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r.items()}


def _shift_left(W, k):
    """Content of W moves k columns left:  W'(c) = W(c+k), edge replicated.
    A pure integer index shift: no interpolation, no seam, no new values."""
    k = int(k)
    n = W.shape[1]
    idx = np.clip(np.arange(n) + k, 0, n - 1)
    return W[:, idx].copy()


def _reindex(r, lwx, rwx):
    out = _copy(r)
    out["LW"], out["RW"] = lwx, rwx
    out["L"] = lwx[:, _OL:_OL + 65].copy()
    out["R"] = rwx[:, _OR:_OR + 129].copy()
    return out


def _shift_r(r, k):
    """Known change: right answer q -> q + k, exactly, for any scene.
    Only the right view's window moves over the sensor (the left view, and
    every matched pixel of the scene, are untouched); L and R stay crops of
    LW and RW."""
    k = int(np.clip(int(round(k)), -_KLIM, _KLIM))
    lw = np.asarray(r["LW"], float)
    rwx = _shift_left(np.asarray(r["RW"], float), k)
    return _reindex(r, lw.copy(), rwx)


def _reflect(r):
    """Known change: q -> 60 - q, exactly.  The left view is mirrored about
    sensor column 136 and the right about column 106 (the difference of the
    axes is half the disparity range); the centre column of L maps onto
    itself, so the answer at the centre is 60 - q exactly."""
    lw = np.asarray(r["LW"], float)
    rw = np.asarray(r["RW"], float)
    xl = np.arange(lw.shape[1])
    xr = np.arange(rw.shape[1])
    lwx = lw[:, np.clip(272 - xl, 0, lw.shape[1] - 1)].copy()
    rwx = rw[:, np.clip(212 - xr, 0, rw.shape[1] - 1)].copy()
    return _reindex(r, lwx, rwx)


def _vflip(r):
    """Known change that leaves the answer alone: rows reversed about the
    centre row 32 (which stays where it is).  Exact for every scene."""
    out = _copy(r)
    for key in ("L", "R", "LW", "RW"):
        out[key] = np.asarray(r[key], float)[::-1, :].copy()
    return out


def prepare(r, rng):
    # every change is an integer re-indexing of the sensor images: no
    # fractional coordinate, no interpolation, no seam.  Nothing to imitate.
    return r


def balance(r, guess, rng):
    """Carry the disparity to a small known amount u (never zero)."""
    g = _as1(guess)
    u = float(rng.uniform(1.2, 2.4))
    k = int(np.clip(int(round(u - g)), -_KLIM, _KLIM))
    return _shift_r(r, k), 1.0, float(k)


def halves(r0, rng):
    """Rows above and below the centre row are independent material.  Each
    half is that material mirrored about row 32, so row 32 (and hence the
    right answer) is unchanged, and the two halves share no rows but row 32."""
    ia = list(range(0, 33)) + list(range(31, -1, -1))
    ib = list(range(64, 32, -1)) + [32] + list(range(33, 65))

    def pick(idx):
        out = _copy(r0)
        for key in ("L", "R", "LW", "RW"):
            out[key] = np.asarray(r0[key], float)[idx, :].copy()
        return out

    return pick(ia), pick(ib)


def exchange(r0, rng):
    """Exact reversal of the measured quantity about the middle of its range:
    q -> 60 - q.  A constant offset at balance survives, a correct program
    does not notice it."""
    return _reflect(r0), -1.0, 60.0


def substitute(r, guess, rng):
    # disparity has a balanced state: a known shift brings it to ~u
    return None


def challenges(r, guess, rng):
    out = []
    out.append(("shift+10", _shift_r(r, 10), 1.0, 10.0))
    out.append(("shift+25", _shift_r(r, 25), 1.0, 25.0))
    out.append(("reflect", _reflect(r), -1.0, 60.0))       # sign / scale errors
    out.append(("vflip", _vflip(r), 1.0, 0.0))              # responds to rows
    b = _copy(r)
    lw = np.asarray(r["LW"], float) + 7.0
    rw = np.asarray(r["RW"], float) - 5.0
    out.append(("brightness", _reindex(b, lw, rw), 1.0, 0.0))
    y, x = np.mgrid[0:_H, 0:_W]
    ramp = 1.0 + 0.10 * (x / (_W - 1.0) - 0.5) + 0.05 * (y / (_H - 1.0) - 0.5)
    g = _copy(r)
    out.append(("uneven_gain", _reindex(g, np.asarray(r["LW"], float) * ramp,
                                        np.asarray(r["RW"], float) * ramp), 1.0, 0.0))
    z = _copy(r)
    out.append(("noise", _reindex(
        z, np.asarray(r["LW"], float) + rng.normal(0.0, 2.0, r["LW"].shape),
        np.asarray(r["RW"], float) + rng.normal(0.0, 2.0, r["RW"].shape)),
        1.0, 0.0))
    return out
