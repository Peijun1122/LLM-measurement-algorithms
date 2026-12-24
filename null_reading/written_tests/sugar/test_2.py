"""Balance test for sugar volume fractions from Raman spectra.
Light model of one exposure: y = off + B * [W-off + sum q_i (P_i-W)] shifted by s points + smooth background + noise (+ spikes).
B, s, background and noise are estimated here by a fit of our own; the volume fraction of the asked program never enters."""
import numpy as np

SD_B, SD_S = 0.03, 0.08          # expected drift of the brightness and of the axis (points); weak priors of the fit


def _offset(r):
    """electronic offset of the detector: the level below the edge of the filter, where no light arrives"""
    k = r["w"] < 260
    return float(np.median(r["W"][k])) if k.sum() > 20 else float(np.percentile(r["W"], 1))


def _whole(r, v):
    """whole counts if the recording has whole counts, so that a changed recording carries no trace in the digits"""
    return np.round(v) if np.all(r["y"] == np.round(r["y"])) else v


def _slope(v):
    return np.gradient(v, axis=-1)


def _fit(r):
    y, w, P, W = (np.asarray(r[k], float) for k in ("y", "w", "P", "W"))
    off = _offset(r)
    L = W - off
    D = P - W
    x = 2 * (w - w[0]) / (w[-1] - w[0]) - 1
    u = max(np.mean(L), 1e-6)
    S = np.vander(x, 4, increasing=True) * u
    ok = np.ones(len(y), bool)
    q = np.zeros(4)
    B, s = 1.0, 0.0
    var = np.maximum(np.median(np.abs(np.diff(y))) ** 2, 1e-6) * np.ones(len(y))
    prior = np.zeros((2, 10))
    prior[0, 4] = 1 / SD_B
    prior[1, 9] = 1 / SD_S
    for it in range(7):
        T = np.c_[D.T, L, S, -_slope(B * (L + q @ D))]
        z = 1 / np.sqrt(var)
        G = np.r_[(T * z[:, None])[ok], prior]
        h = np.r_[((y - off) * z)[ok], 1 / SD_B, 0.0]
        c = np.linalg.lstsq(G, h, rcond=None)[0]
        B = float(np.clip(c[4] + 0.0, 0.7, 1.4))
        q = np.clip(c[:4] / B, -0.5, 1.5)
        s = float(np.clip(c[9], -0.5, 0.5))
        e = y - off - T @ c
        light = np.maximum(T[:, :5] @ c[:5], 0)
        if it > 1:
            m = np.abs(e) < 4.5 * np.sqrt(var)
        else:
            f = np.sqrt(1 + light / u)
            m = np.abs(e) < 6 * 1.48 * np.median(np.abs(e) / f) * f
        N = np.c_[np.ones(len(y)), light]
        v = np.maximum(var, 1e-9)
        for _ in range(2):       # variance = read noise + gain * light
            a = np.linalg.lstsq((N / v[:, None])[m], (e * e / v)[m], rcond=None)[0]
            a = np.maximum(a, [1e-3 * np.mean(e[m] ** 2), 0])
            v = N @ a
        var = np.maximum(v, 1e-9)
        ok = np.abs(e) < 5 * np.sqrt(var)
    return dict(off=off, L=L, D=D, x=x, u=u, B=B, q=q, s=s, bg=S @ c[5:9], var=var, res=e,
                spike=np.abs(e) > 6 * np.sqrt(var), read=a[0], gain=a[1])


def _sugar(F, d):
    """light of the amounts d of the four solutions in place of water, as this exposure would have recorded it"""
    v = d @ F["D"]
    return F["B"] * (v - F["s"] * _slope(v))


def _new(r, **k):
    o = {a: (b.copy() if isinstance(b, np.ndarray) else b) for a, b in r.items()}
    o.update(k)
    return o


def prepare(r, rng):
    return r                     # nothing is resampled and whole counts stay whole: no traces


def balance(r, guess, rng):
    """take out guess minus a small random amount; the rest is nearly pure water"""
    F = _fit(r)
    g = np.nan_to_num(np.asarray(guess, float), nan=0.2)
    c = np.clip(g, 0, 1) - rng.uniform(0.01, 0.09, 4)
    return _new(r, y=_whole(r, r["y"] - _sugar(F, c))), 1.0, -c


def halves(r0, rng):
    """split the light in two: y+n and y-n with n drawn with the noise of y are independent, each with twice the variance"""
    F = _fit(r0)
    n = rng.standard_normal(len(r0["y"])) * np.sqrt(F["var"])
    return _new(r0, y=_whole(r0, r0["y"] + n)), _new(r0, y=_whole(r0, r0["y"] - n))


def exchange(r0, rng):
    """mirror what must not matter (brightness, background, axis shift, spikes) about its nominal value,
    and replace the stock solutions by ones that are three times as strong: the right answer is a third"""
    F = _fit(r0)
    B, s = F["B"], F["s"]
    v = F["L"] + F["q"] @ F["D"]
    y = r0["y"] + (2 - 2 * B) * v + 2 * s * _slope(v) - 2 * F["bg"] - 2 * np.where(F["spike"], F["res"], 0)
    return _new(r0, y=_whole(r0, y), P=r0["W"] + 3 * (r0["P"] - r0["W"])), 1 / 3, np.zeros(4)


def challenges(r, guess, rng):
    F = _fit(r)
    y, P, W = r["y"], r["P"], r["W"]
    D = P - W
    z = np.zeros(4)
    out = []
    # stock solutions in another order
    p = np.roll(np.arange(4), rng.integers(1, 4))
    out.append(("order", _new(r, P=P[p].copy()), np.eye(4)[p], z))
    # stock solutions of another strength
    k = rng.uniform(0.7, 1.5, 4)
    out.append(("strength", _new(r, P=W + k[:, None] * D), np.diag(1 / k), z))
    # the solvent already contains sugar: W' = W + c D
    c = rng.uniform(0.02, 0.08, 4)
    t = 1 - c.sum()
    out.append(("solvent", _new(r, W=W + c @ D), np.eye(4) + np.outer(c, np.ones(4)) / t, -c / t))
    # a known amount of one solution more
    d = np.zeros(4)
    d[rng.integers(4)] = rng.uniform(0.1, 0.2)
    out.append(("addition", _new(r, y=_whole(r, y + _sugar(F, d))), 1.0, d))
    # another smooth background
    a = rng.choice([-1, 1], 3) * rng.uniform(0.5, 1, 3) * 0.02 * F["u"]
    x = F["x"]
    out.append(("background", _new(r, y=_whole(r, y + a[0] + a[1] * x + a[2] * (2 * x * x - 1))), 1.0, z))
    # another brightness
    b = 1 + rng.choice([-1, 1]) * rng.uniform(0.03, 0.05)
    out.append(("brightness", _new(r, y=_whole(r, F["off"] + b * (y - F["off"]))), 1.0, z))
    # axis moved by a fraction of a point (the noise stays where it is)
    h = rng.choice([-1, 1]) * rng.uniform(0.1, 0.2)
    out.append(("shift", _new(r, y=_whole(r, y - h * F["B"] * _slope(F["L"] + F["q"] @ F["D"]))), 1.0, z))
    # two spikes
    j = rng.choice(np.flatnonzero((r["w"] > 400) & (r["w"] < 3400)), 2, replace=False)
    v = y.copy()
    v[j] += rng.uniform(15, 40, 2) * np.sqrt(F["var"][j])
    out.append(("spike", _new(r, y=_whole(r, v)), 1.0, z))
    return out
