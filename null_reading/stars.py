"""Reading by substitution for stars in crowded fields (relative flux).

An error that comes from the neighbours does not shrink with the flux of the star, so nothing is gained near zero. A
recorded star of the same image, scaled to a known flux, is laid on four places without a detected star that are as
crowded as the surroundings of the star itself (recordings/clusters.py). The error on them is the reading."""
import numpy as np

from known_changes import stars
from known_changes.programs import call, load


def read(path, Z, idx, simple=None):
    program, out = load(path), []
    a, b = stars.RIM, stars.RIM + stars.READ
    for i in idx:
        known, e = max(float(Z["V"][i]), 1.0), []
        for stamp in Z["F"][i].astype(float):
            if np.isfinite(stamp).all():
                f = call(program, [stamp[a:b, a:b], Z["P"][Z["g"][i]], float(Z["sd"][Z["g"][i]])], 1)[0]
                e.append(min(abs(f - known) / known, 1.0) if np.isfinite(f) else 1.0)
        out.append(np.mean(e) if e else np.nan)
    e = np.array(out)
    return e, e, np.zeros(len(e)), np.zeros(len(e))
