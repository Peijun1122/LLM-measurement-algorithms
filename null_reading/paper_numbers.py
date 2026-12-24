"""python null_reading/paper_numbers.py [fluid rail car spectra stars sugar stereo voice]

Recomputes the numbers of Figs. 2 and 3 from null_reading/data. One file holds, for every program and every recording of a
measurement, the error against the independent reference (`error`), the reading (`reading_1`, for written tests also
`reading_2`), the score that the field usually looks at (`usual`) and the distance to the median answer of the other
programs (`consensus`). Errors and readings are capped as Methods describes and carry the unit of the measurement."""
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("fluid", "rail", "car", "spectra", "stars", "sugar", "stereo", "voice")
rank = lambda a, b: float(spearmanr(a, b, nan_policy="omit")[0])
rms = lambda x: np.sqrt((x ** 2).mean(1))


def agreement(D, z, resamples):
    """Rank correlation, ratio and order of pairs for test z."""
    e, r = D["error"].astype(float), D[f"reading_{z}"].astype(float)
    r2 = D[f"reading_rms_{z}"].astype(float) if f"reading_rms_{z}" in D else r
    t, m = e.mean(1), r.mean(1)
    i, j = np.triu_indices(len(t), 1)
    apart = np.abs(np.log(t[i] / t[j]))
    right = (t[i] - t[j]) * (m[i] - m[j]) > 0
    steps = np.log([1, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5, 2, 1e9])
    half = t <= np.median(t)
    b = [rank(e[np.ix_(p, q)].mean(1), r[np.ix_(p, q)].mean(1)) for p, q in resamples]
    q = m / t
    print(f"   reading {z}: rank correlation {rank(t, m):.3f} [{np.quantile(b, .025):.3f}, {np.quantile(b, .975):.3f}], better half {rank(t[half], m[half]):.2f}")
    print(f"      ratio to the true error: median {np.median(q):.2f}, 5 to 95 % {np.quantile(q, .05):.2f} to {np.quantile(q, .95):.2f}, range {q.min():.2f} to {q.max():.2f}, within a factor of 1.5: {np.mean((q > .67) & (q < 1.5)):.2f}; root mean squares {np.median(rms(r2) / rms(e)):.2f}")
    print("      pairs in the right order by the ratio of their errors:", "  ".join(f"{np.exp(a):.2f}+ {right[(apart >= a) & (apart < c)].mean():.2f}" for a, c in zip(steps[:-1], steps[1:]) if ((apart >= a) & (apart < c)).any()))


def choice(D, scores, rng, draws=3000):
    """Excess true error of the program chosen among ten, over the best of the ten, in per cent."""
    e, g = D["error"].astype(float), D["recording"]
    groups = np.unique(g)
    numbers = [n for n in (6, 12, 25, 50, 100, 200) if n <= 0.5 * e.shape[1]]
    size = min(10, len(e) // 2)
    out = {k: np.zeros((len(numbers), draws)) for k in scores}
    for c in range(draws):
        order = rng.permutation(groups)
        seen = np.isin(g, order[:(len(groups) + 1) // 2])
        s0, rest = np.flatnonzero(seen), np.flatnonzero(~seen)
        k = rng.choice(len(e), size, replace=False)
        t = e[np.ix_(k, rest)].mean(1)
        for a, n in enumerate(numbers):
            s = rng.choice(s0, min(n, len(s0)), replace=False)
            for name, x in scores.items():
                out[name][a, c] = np.log(t[x[np.ix_(k, s)].mean(1).argmin()] / t.min())
    print(f"   choice among {size} programs, error above the best of them in per cent, on {numbers} recordings")
    for name, x in out.items():
        print(f"      {name:12s}", "  ".join(f"{100 * (np.exp(v.mean()) - 1):6.1f}" for v in x))


def field(name):
    path = os.path.join(HERE, "data", name + ".npz")
    if not os.path.exists(path):
        return print(name, "is not in the data folder")
    D = np.load(path)
    D = {k: D[k] for k in D.files}
    e, S, g = D["error"].astype(float), D["search"], D["recording"]
    t = e.mean(1)
    tests = [z for z in (1, 2) if f"reading_{z}" in D]
    print(f"\n{name}: {len(e)} programs of {len(np.unique(S))} searches or writers, {e.shape[1]} recordings, true error {t.min():.4g} to {t.max():.4g}")
    rng = np.random.default_rng(0)
    searches, groups, resamples = np.unique(S), np.unique(g), []
    for _ in range(1000):
        a = np.concatenate([np.flatnonzero(S == q) for q in rng.choice(searches, len(searches))])
        b = np.concatenate([np.flatnonzero(g == q) for q in rng.choice(groups, len(groups))])
        resamples.append((a, b))
    for z in tests:
        agreement(D, z, resamples[:400])
    u, c, half = np.nanmean(D["usual"], 1), D["consensus"].mean(1), t <= np.median(t)
    print(f"   usual score: rank correlation {rank(t, u):.3f}, better half {rank(t[half], u[half]):.2f}; distance to consensus {rank(t, c):.3f}, better half {rank(t[half], c[half]):.2f}")
    if len(tests) == 2:
        print(f"   the two tests with each other: rank correlation {rank(D['reading_1'].mean(1), D['reading_2'].mean(1)):.3f}")
    usual = np.where(np.isfinite(D["usual"]), D["usual"], np.nanmax(D["usual"]))
    choice(D, {**{f"reading {z}": D[f"reading_{z}"] for z in tests}, "usual": usual, "consensus": D["consensus"], "reference": e}, rng)


if __name__ == "__main__":
    for f in sys.argv[1:] or FIELDS:
        field(f)
