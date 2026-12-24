"""The exam for the light of a star in a crowded field.

The world at rest is part of the image, as any place without a visible star. A recorded star of known light was laid on
four such places per star, as crowded as the surroundings of the star itself, found again by the same peak finder and cut
out like every other star (see recordings/clusters.py). The program has to return the light that was laid there.
"""
import numpy as np

from .programs import call, load

READ, RIM = 48, 8


def part(job):
    path, windows, idx = job
    program, Z = load(path), np.load(windows)
    profile, noise, g, light, laid = (Z[k] for k in ("P", "sd", "g", "V", "F"))
    out = np.full((len(idx), laid.shape[1]), np.nan)
    for row, i in enumerate(idx):
        for k, stamp in enumerate(laid[i].astype(float)):
            if np.isfinite(stamp).all():
                read = stamp[RIM:RIM + READ, RIM:RIM + READ]
                f = call(program, [read, profile[g[i]], float(noise[g[i]])], 1)[0]
                out[row, k] = min(abs(f - light[i]) / light[i], 1.0) if np.isfinite(f) else 1.0
    return idx, out


def judged_error(errors, Z):
    """Error as a fraction of the light, mean over the places of a star and then over stars."""
    e = np.nansum(errors, 1) / np.maximum(np.isfinite(errors).sum(1), 1)
    return e.mean(), "of the star's light", {f"cluster {c + 1}": e[Z["g"] == c].mean().round(4) for c in np.unique(Z["g"])}
