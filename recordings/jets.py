"""Image pairs of a seeded jet with a second camera system as reference (Neal et al., 4TU.ResearchData).

doi 10.4121/13663376 (unsteady core), 10.4121/13649885 (turbulent region), 10.4121/13341842 (steady core).
Keep the downloaded zip files in any folders below `jets`. A condition has its images in MS_*.zip and the velocity
fields of the camera system with the higher dynamic range in HDR_*.zip.
"""
import io
import re
import zipfile

import numpy as np
from PIL import Image

from . import folder

CONDITIONS = ("F001", "F005", "H015", "H016", "H017", "B008", "B009", "B010", "B011", "B012", "B013", "B014", "B015", "B016")
PAD, SIZE = 96, 160


def number(name):
    return int(re.search(r"B(\d+)\.", name)[1])


def archives(condition):
    """Paths of the images and of the reference fields."""
    found = [p for p in folder("jets").rglob("*.zip") if p.parent.name == condition]
    return [next(p for p in found if p.name.lower().startswith(start)) for start in ("ms", "hdr")]


def members(archive, *endings):
    return {number(n): n for n in archive.namelist() if n.lower().endswith(endings)}


def coverage(condition):
    """Instants and the rectangle with a valid reference. Only positions and the valid flag are parsed here."""
    z = zipfile.ZipFile(archives(condition)[1])
    names = members(z, ".dat")
    middle = min(sorted(names), key=lambda n: abs(n - 250))
    rows = [line.split() for line in z.read(names[middle]).decode("ascii", "replace").split("\n")[3:] if line.strip()]
    P = np.array([(float(r[0]), float(r[1])) for r in rows if r[5] == "1"])
    return sorted(names), (int(P[:, 0].min()), int(P[:, 0].max()), int(P[:, 1].min()), int(P[:, 1].max()))


def image(archive, names, n):
    A = np.array(Image.open(io.BytesIO(archive.read(names[n])))).astype(float)
    return np.pad(A, PAD, constant_values=np.median(A))


def places(condition, later, per_instant, seed):
    """Random places (instant, x, y); the centre of the window is (x + 23.5, y + 23.5).

    later = 0 gives the 30 development instants, later > 0 the instants that many images after them.
    """
    images = members(zipfile.ZipFile(archives(condition)[0]), ".tif", ".tiff")
    instants, (x0, x1, y0, y1) = coverage(condition)
    usable = [n for n in instants if n in images and n + 1 in images]
    development = [usable[k] for k in np.unique(np.linspace(0, len(usable) - 1, 30).round().astype(int))]
    chosen = development if later == 0 else [n + later for n in development[:-1]]
    rng = np.random.default_rng(seed + CONDITIONS.index(condition))
    return [(n, int(rng.integers(x0 + 5, x1 - 4)) - 24, int(rng.integers(y0 + 5, y1 - 4)) - 24) for n in chosen for _ in range(per_instant)]


def windows(condition, places):
    """Windows (A, B, fixed, background) of 160 x 160 pixels around every place, from the images alone."""
    archive = zipfile.ZipFile(archives(condition)[0])
    names = members(archive, ".tif", ".tiff")
    used = {k for n, _, _ in places for k in (n, n + 1)}
    others = [k for k in sorted(names) if k not in used]
    season = np.stack([image(archive, names, others[k]) for k in np.linspace(0, len(others) - 1, 40).round().astype(int)])
    background = np.median(season, 0)
    images = {k: image(archive, names, k) for k in used}

    def cut(A, x, y):
        return A[..., y + PAD - 56:y + PAD + 104, x + PAD - 56:x + PAD + 104]

    def fixed_pattern(stack):
        """What stands out by six standard errors over 40 images belongs to the camera side."""
        mean, error = np.mean(stack, 0), np.std(stack, 0) / np.sqrt(len(stack)) + 1e-6
        above = mean - np.median(mean)
        return np.where(np.abs(above) > 6 * error, above, 0)

    return [(cut(images[n], x, y), cut(images[n + 1], x, y), fixed_pattern(cut(season, x, y)), cut(background, x, y)) for n, x, y in places]


def reference(condition, places):
    """Displacement of the second camera system, averaged over the central 10 x 10 pixels."""
    z = zipfile.ZipFile(archives(condition)[1])
    names, fields, out = members(z, ".dat"), {}, []
    for n, x, y in places:
        if n not in fields:
            fields[n] = np.loadtxt(io.StringIO("\n".join(z.read(names[int(n)]).decode("ascii", "replace").split("\n")[3:])))
        F = fields[n]
        near = (F[:, 5] == 1) & (np.abs(F[:, 0] - x - 23.5) <= 5) & (np.abs(F[:, 1] - y - 23.5) <= 5)
        out.append(F[near, 2:4].mean(0) if near.sum() >= 5 else (np.nan, np.nan))
    return np.array(out)
