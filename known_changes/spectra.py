"""The exam for pairs of stellar spectra.

A window holds the same stretch of the spectrum of one star on two nights, 1280 pixels of 800 m/s each, and the
transmission of the Earth's atmosphere. The program reads the central 1024 pixels. A known velocity moves the lines of
the star in the second spectrum, and the lines of the atmosphere stay. A star has one velocity along the line of sight,
so the question about the surroundings does not exist here.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter

from . import displacements
from .programs import call, load

READ, RIM, STEP = 1024, 128, 800.0              # pixels, pixels, m/s per pixel
SIZE = READ + 2 * RIM
UNIT, CAP = 8000.0, 400.0                       # m/s


def read_by_program(S):
    return S[RIM:RIM + READ]


def answer(program, A, B, atmosphere):
    return call(program, [read_by_program(q) for q in (A, B, atmosphere)], 1)[0]


def envelope(S):
    return np.maximum(gaussian_filter1d(percentile_filter(S, 95, 301, mode="nearest"), 100, mode="nearest"), 1e-6)


def move(S, d):
    """Displace a spectrum by d pixels with a Fourier shift; the straight line between its ends is taken out first."""
    n = len(S)
    x, a, b = np.arange(n), S[:8].mean(), S[-8:].mean()

    def line(x):
        return a + (b - a) * x / (n - 1)

    return np.fft.irfft(np.fft.rfft(S - line(x)) * np.exp(-2j * np.pi * np.fft.rfftfreq(n) * d), n) + line(x - d)


def star_alone(A, B, atmosphere, velocity):
    """The second spectrum without the atmosphere; under opaque lines the star is taken from the first night."""
    opaque, clear = atmosphere < 0.5, np.maximum(atmosphere, 0.5)
    S = B / clear
    if not opaque.any():
        return S
    x = np.arange(SIZE)
    first = np.interp(x, x[~opaque], (A / clear)[~opaque])
    filled = np.interp(x - velocity / STEP, x, first / envelope(first)) * envelope(S)
    return np.where(opaque, filled, S)


def halves(A, B, velocity, seed):
    """Two pairs that keep the lines in a random half of the 64-pixel blocks; the blocks travel with the star."""
    x = np.arange(SIZE)
    blocks = np.random.default_rng(seed + 5).permutation(np.arange(40) % 2) > 0
    taper = np.hanning(11) / np.hanning(11).sum()
    keep = np.convolve(np.r_[[0.0] * 5, blocks[(x // 64) % 40].astype(float), [0.0] * 5], taper, "valid")
    moved = np.interp(x - velocity / STEP, x, keep)
    a, b = envelope(A), envelope(B)
    return [(a + u * (A - a), b + w * (B - b)) for u, w in ((keep, moved), (1 - keep, 1 - moved))]


def exam(program, A, B, atmosphere, typical, top_speed, seed):
    """Squared error of one pair, split into (response, leak = 0, split)."""
    plain = answer(program, A, B, atmosphere)
    D = displacements.along_the_line(typical, top_speed, np.random.default_rng(seed + 77), UNIT)
    star = star_alone(A, B, atmosphere, typical)
    g = [answer(program, A, move(star, d / STEP) * atmosphere, atmosphere) - plain for d in D]
    bend = np.mean([(g[0] - g[1] * D[0] / D[1]) ** 2, (g[2] - g[3] * D[2] / D[3]) ** 2])
    response = ((g[1] / D[1] - 1) ** 2 + (g[3] / D[3] - 1) ** 2) / 2 * typical ** 2 + bend
    a, b = [answer(program, *pair, atmosphere) for pair in halves(A, B, typical, seed)]
    return response, 0.0, (a - b) ** 2 / 4


def part(job):
    path, windows, idx = job
    program, Z = load(path), np.load(windows)
    return idx, np.array([exam(program, *(Z[k][i].astype(float) for k in "ABT"), Z["V"][i], Z["vmax"][i], int(Z["q"][i])) for i in idx])


def judged_error(terms, Z):
    """Error in metres per second, mean over pairs."""
    e = np.minimum(np.sqrt(np.nan_to_num(terms.sum(1), nan=CAP ** 2)), CAP)
    return e.mean(), "metres per second", {str(s): e[Z["g"] == s].mean().round(2) for s in np.unique(Z["g"])}
