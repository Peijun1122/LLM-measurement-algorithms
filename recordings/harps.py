"""Stellar spectra of the HARPS spectrograph (ESO science archive, archive.eso.org, no login needed).

Keep the spectra in `harps/<star>/*.fits`; `download` fetches the files listed in spectra.json, 16 nights per star.
The lines of a star move with the velocity of the Earth along the line of sight, which is known to better than one
metre per second. The lines of the Earth's atmosphere do not move. All spectra are put on a grid with a constant
velocity step in the frame of the observatory, which is what the detector recorded.
"""
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, median_filter, percentile_filter

from . import folder

LIGHT, STEP = 299792458.0, 800.0                                        # m/s, m/s per pixel
FIRST, LAST = 4000.0, 6905.0                                            # angstrom
PIXELS = int(np.log(LAST / FIRST) * LIGHT / STEP)
GRID = FIRST * np.exp(np.arange(PIXELS) * STEP / LIGHT)
READ, RIM = 1024, 128
DEVELOPMENT = ("HD10700", "HD154577", "Gl581")
TEST = ("HD210302", "HD1581", "HD69830", "HD4628", "HD85512", "HD217987", "Gl699")
PERSPECTIVE = {"Gl699": 4.50, "HD217987": 2.1, "Gl581": 0.2}            # perspective acceleration, m/s per year


def download(star):
    """Fetch the spectra of a star from the archive."""
    names = json.loads((Path(__file__).parent / "spectra.json").read_text())[star]
    (folder("harps") / star).mkdir(parents=True, exist_ok=True)
    for name in names:
        target = folder("harps") / star / (name.replace(":", "_") + ".fits")
        if not target.exists():
            urllib.request.urlretrieve("https://dataportal.eso.org/dataPortal/file/" + name, target)


def header(data):
    """Keys of one FITS header and the position behind it."""
    keys, i = {}, 0
    while True:
        block, i, end = data[i:i + 2880].decode("ascii", "replace"), i + 2880, False
        for k in range(0, 2880, 80):
            card = block[k:k + 80]
            end |= card.startswith("END     ")
            m = re.match(r"(?:HIERARCH )?([^=]+?)\s*=\s*('(?:[^']|'')*'|[^/]*)", card)
            if m:
                keys[m[1].strip()] = m[2].strip().strip("'").strip()
        if end:
            return keys, i


def spectrum(path):
    """Wavelength, flux, velocity of the Earth towards the star (km/s) and date of one file."""
    data = Path(path).read_bytes()
    main, i = header(data)
    table, j = header(data[i:])
    n = int(table["TFORM1"][:-1])
    wavelength = np.frombuffer(data, ">f8", n, i + j).astype(float)
    flux = np.frombuffer(data, ">f4", n, i + j + 8 * n).astype(float)
    return wavelength, flux, float(main["ESO DRS BERV"]), float(main["MJD-OBS"])


def season(star):
    """All nights of a star on the grid, with the velocity of the Earth and the dates; cached."""
    cache = folder("harps") / f"{star}.npz"
    if not cache.exists():
        F, earth, dates = [], [], []
        for path in sorted((folder("harps") / star).glob("*.fits")):
            w, x, b, t = spectrum(path)
            w = w / (1 + b * 1e3 / LIGHT) / (1 + 1.55e-8)               # back to the frame of the observatory
            F.append(CubicSpline(w, x)(GRID).astype(np.float32))
            earth.append(b)
            dates.append(t)
        np.savez(cache, F=np.array(F), berv=np.array(earth), mjd=np.array(dates))
    return np.load(cache)


def flat(S, width=301):
    """Divide by a smooth upper envelope."""
    return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, width), width / 3), 1e-9)


def roll(S, d):
    k = np.fft.rfftfreq(S.shape[-1])
    return np.fft.irfft(np.fft.rfft(S) * np.exp(-2j * np.pi * k * d), S.shape[-1])


def atmosphere(star):
    """Transmission of the Earth's atmosphere, from the unlabelled nights of the star; cached.

    The nights are aligned by correlation of the whole spectrum. The known velocity of the Earth is not used.
    """
    cache = folder("harps") / f"{star}_still.npz"
    if not cache.exists():
        R = np.stack([flat(q.astype(float)) for q in season(star)["F"]])
        gap = (GRID > 5295) & (GRID < 5350)                             # between the two detectors
        R = np.where(gap | ~np.isfinite(R) | (R <= 0.01), 1.0, np.minimum(R, 1.5))
        lines = np.fft.rfft(np.where((GRID > 4400) & (GRID < 5850), 1 - R, 0.0), axis=1)
        shifts, lag = [], np.arange(-90, 91)
        for g in lines:
            c = np.fft.irfft(g * np.conj(lines[0]), PIXELS)[lag]
            i = int(np.clip(c.argmax(), 1, len(lag) - 2))
            shifts.append(lag[i] + 0.5 * (c[i - 1] - c[i + 1]) / (c[i - 1] - 2 * c[i] + c[i + 1]))
        T = np.ones(PIXELS)
        for _ in range(4):
            alone = np.median([roll(r / T, -d) for r, d in zip(R, shifts)], 0)
            Q = np.stack([r / np.maximum(roll(alone, d), 0.05) for r, d in zip(R, shifts)])
            typical = np.median(Q, 0)
            error = 1.2533 * 1.4826 * np.median(np.abs(Q - typical), 0) / np.sqrt(len(R))
            error = np.maximum(median_filter(error, 101), 5e-4)
            hit = np.abs(typical - 1) > 6 * error
            hit &= np.convolve(hit, np.ones(3), "same") >= 2
            T = np.where(np.convolve(hit, np.ones(5), "same") > 0, np.clip(typical, 0.03, 1.5), 1.0)
        np.savez(cache, T=T.astype(np.float32))
    return np.load(cache)["T"]


def windows(star, n, seed, low=4400.0, high=6900.0):
    """Random pairs of nights at random places of the spectrum, and their description (night, night, pixel)."""
    S, T, rng = season(star)["F"], atmosphere(star), np.random.default_rng(seed)
    a, b = np.searchsorted(GRID, [low, high])
    out, places = [], []
    while len(out) < n:
        i, j = rng.choice(len(S), 2, replace=False)
        k = int(rng.integers(a + RIM, b - READ - RIM))
        w = np.s_[k - RIM:k + READ + RIM]
        A, B = S[i][w].astype(float), S[j][w].astype(float)
        if min(np.percentile(A, 5), np.percentile(B, 5)) > 0:
            out.append((A / np.median(A), B / np.median(B), T[w].astype(float)))
            places.append((i, j, k))
    return out, np.array(places)


def reference(star, places):
    """Change of the Earth's velocity along the line of sight, with the perspective acceleration of nearby stars."""
    Z = season(star)
    earth, dates = (Z[k][places[:, 1]] - Z[k][places[:, 0]] for k in ("berv", "mjd"))
    return -earth * 1e3 + PERSPECTIVE.get(star, 0.0) * dates / 365.25
