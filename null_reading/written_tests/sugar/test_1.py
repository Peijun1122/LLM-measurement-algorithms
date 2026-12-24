"""Balance test for a Raman mixture program: tare the balance through the references.

With D_i = P_i - W any recording is y = s (W + sum q_i D_i) + smooth background, whatever the brightness s.
Replace the solvent by a sugar solution of known composition g, W' = W + g.D, and the stocks by P_i' = W' + k D_i. Then
    y = s (W' + sum (q_i - g_i)/k D_i') + background       identically, for every q, s, background, noise and any g,
so the right answer becomes (q - g)/k. The spectrum y is not touched: no seam, no interpolation, no added noise.
balance() takes half of the sugar out this way and half by subtraction from y (see there).
(Only an error of the references P, W themselves is not seen: it stays in both weighings.)"""
import numpy as np
from numpy.polynomial import legendre


def _copy(r): return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r.items()}


def _tare(r, g, k=1.0):
    """solvent = water + known sugar g, stocks k times as strong (number or 4 numbers); right answer (q - g)/k"""
    o = _copy(r); D = r["P"] - r["W"]; k = np.ones(4) * k
    o["W"] = r["W"] + g @ D; o["P"] = o["W"] + k[:, None] * D
    return o, np.diag(1 / k), -np.asarray(g, float) / k


def _light(r): return float(np.mean(r["W"] - np.percentile(r["W"], 2)))


def _fit(r):
    """own description of the exposure, used only for the SIZE of disturbances, never for a right answer:
    mixture, brightness, axis shift, smooth background (Legendre 0..8, weak priors), residual and local noise level"""
    y, W = r["y"], r["W"]; D = r["P"] - W; n = len(y); L = _light(r); B = legendre.legvander(np.linspace(-1, 1, n), 8).T
    box = np.ones(61) / 61; pad = lambda v: np.convolve(np.pad(v, 30, mode="reflect"), box, "valid")
    sd = np.sqrt(np.maximum(W, 1)) * .6; keep = np.ones(n, bool); G = np.gradient(W)
    prior = np.r_[np.full(4, 1e3), .05, .3, L * np.r_[1., .1, .1, .03, np.full(5, .01)]]
    for _ in range(4):
        X = np.vstack([D, W, G, B]); Xs = X[:, keep] / sd[keep]
        C = np.linalg.inv(Xs @ Xs.T + np.diag(1 / prior ** 2)); c = C @ (Xs @ ((y - W)[keep] / sd[keep]))
        smooth = W * (1 + c[4]) + c[:4] @ D; G = np.gradient(smooth); res = y - W - c @ X
        a = np.abs(res); sd = np.maximum(1.2533 * pad(np.minimum(a, 4 * sd)), 1e-6); keep = a < 5 * sd
    return {"c": c, "C": C, "B": B, "G": G, "s": 1 + c[4], "res": res, "sd": sd}


def prepare(r, rng):
    return r                       # the changes leave no trace in the spectrum


def balance(r, guess, rng):
    """carry to a small rest of 0.03 to 0.08 of each sugar (less where there is less); real amounts only, never negative.
    Half of the known amount goes into the solvent (exact). The other half is subtracted from the spectrum, s h.D: a tare of everything
    would charge a program with the noise of its water coefficient, which does not enter its answer on ordinary recordings.
    Size of the mistake: s is measured to 0.3 % (long) or 1 % (short exposures), so (ds/s) |h| = 0.001 or 0.003 at most, typically."""
    h = np.maximum(np.nan_to_num(np.asarray(guess, float)) - rng.uniform(.03, .08, 4), 0.) / 2
    o = _copy(r); o["y"] = r["y"] - _fit(r)["s"] * (h @ (r["P"] - r["W"])); o, A, b = _tare(o, h)
    return o, A, b - h


def halves(r0, rng):
    """y + n and y - n, n an independent copy of the noise of this exposure: its own residual, displaced and with random signs
    in short blocks. Each has twice the noise variance, the noises are uncorrelated, half the difference is the answer to n."""
    f = _fit(r0); n = len(f["res"]); z = f["res"] / f["sd"]; lag = int(rng.integers(12, 60)) * int(rng.choice([-1, 1]))
    e = np.roll(z, lag) * np.repeat(rng.choice([-1., 1.], n // 8 + 1), 8)[:n] * f["sd"]
    a, b = _copy(r0), _copy(r0); a["y"] = r0["y"] + e; b["y"] = r0["y"] - e
    return a, b


def exchange(r0, rng):
    """stocks three times as strong (right answer / 3; the spectrum is the same, a constant offset c shows up as c),
    and the smooth background and axis shift of this exposure turned to the other side (right answer unchanged)."""
    f = _fit(r0); c = rng.multivariate_normal(f["c"], f["C"])      # as probable as the best values, so sizes are not shrunk
    o, A, b = _tare(r0, np.zeros(4), 3.); o["y"] = r0["y"] - 2 * (c[6:] @ f["B"] + c[5] * f["G"])
    return o, A, b


def challenges(r, guess, rng):
    f = _fit(r); L = _light(r); n = len(r["y"]); D = r["P"] - r["W"]; I = np.eye(4); z = np.zeros(4); out = []
    g = np.clip(np.nan_to_num(np.asarray(guess, float)), 0, 1)
    def new(y): o = _copy(r); o["y"] = y; return o
    # half of the sugar into the solvent: a multiple of the truth, shrinking, crosstalk
    out.append(("half_tare", *_tare(r, g * rng.uniform(.4, .6))))
    # stocks of unequal, known strength: absolute scale, constant offsets, a weak component beside strong ones
    out.append(("stock_strength", *_tare(r, z, rng.permutation([1., 1.4, 1.8, 2.2]))))
    # one sugar replaced by another; the only approximate one: brightness known to 0.3 % (long) or 1 % (short), so wrong by about 0.001 or 0.003
    i, j = int(np.argmax(g)), int(np.argmin(g)); a = rng.uniform(.4, .7) * g[i]; b = z.copy(); b[i], b[j] = -a, a
    out.append(("swap_sugar", new(r["y"] + f["s"] * (b @ D)), I, b))
    # brighter or darker exposure
    out.append(("brightness", new(r["y"] * (1 + rng.choice([-1, 1]) * rng.uniform(.03, .06))), I, z))
    # another smooth background
    k = rng.normal(size=5) * L * np.array([.04, .03, .02, .01, .01])
    out.append(("background", new(r["y"] + k @ f["B"][:5]), I, z))
    # axis moved by a fraction of a point, first order, without interpolating the noise (rest: shift^2/2 x curvature)
    out.append(("axis_shift", new(r["y"] + rng.choice([-1, 1]) * rng.uniform(.15, .3) * f["G"]), I, z))
    # two spoilt points in the sugar bands
    y = r["y"].copy(); p = rng.choice(np.flatnonzero((r["w"] > 350) & (r["w"] < 1500)), 2, replace=False); y[p] += rng.uniform(20, 50, 2) * f["sd"][p]
    out.append(("spike", new(y), I, z))
    return out
