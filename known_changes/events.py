"""The exam for patches of an event camera.

An event has a place, a time and a sign. A known velocity moves every event by velocity x time. An event marks the
moment at which an edge reaches a pixel, so a moved event stays exactly on the moved edge and is not rounded. Events of
pixels that fire whatever passes in front of them belong to the sensor (`own`) and never move.
"""
import numpy as np

from . import displacements
from .programs import call, load

UNIT = 0.05                                     # velocities are counted in pixels per 50 ms
CAP = 5.0                                       # 100 pixels per second


class Patch:
    """One patch: x, y, t, p, own, with a rim around the (2 half) x (2 half) pixels that a program reads."""

    def __init__(self, x, y, t, p, own, half):
        self.x, self.y, self.t, self.p, self.own, self.half = x, y, t, p, own, half
        self.inner = 16                         # half width of the central region

    def read_by_program(self, x, y, keep=None):
        k = (np.abs(x) < self.half) & (np.abs(y) < self.half)
        if keep is not None:
            k &= keep
        order = np.argsort(self.t[k], kind="stable")
        return [q[k][order] for q in (x, y, self.t, self.p)]

    def at_centre(self, velocity):
        x, y = self.x - velocity[0] / UNIT * self.t, self.y - velocity[1] / UNIT * self.t
        return (np.abs(x) < self.inner) & (np.abs(y) < self.inner)

    def pushed(self, d, velocity, surroundings_only):
        moves = ~self.own & ~self.at_centre(velocity) if surroundings_only else ~self.own
        x, y = self.x + d[0] / UNIT * self.t, self.y + d[1] / UNIT * self.t
        return self.read_by_program(np.where(moves, x, self.x), np.where(moves, y, self.y))

    def halves(self, velocity, seed):
        """Blocks of 4 x 4 pixels that travel with the motion, divided at random into two halves."""
        x, y = self.x - velocity[0] / UNIT * self.t, self.y - velocity[1] / UNIT * self.t
        block = (np.floor((y + 60) / 4).astype(int) * 64 + np.floor((x + 60) / 4).astype(int)) % 4096
        first = (np.random.default_rng(seed + 5).permutation(4096) < 2048)[block]
        return [self.read_by_program(self.x, self.y, keep) for keep in (first, ~first)]


def answer(program, events):
    return call(program, events, 2, limit=2000) * UNIT


def exam(program, patch, typical, top_speed, difference, seed):
    """Squared error of one patch, split into (response, leak, split)."""
    plain = answer(program, patch.read_by_program(patch.x, patch.y))
    velocity = np.nan_to_num(plain)
    D = displacements.in_the_plane(typical, top_speed, np.random.default_rng(seed + 77))
    per_unit = np.linalg.inv(np.stack([D[1], D[3]], 1))

    def response(surroundings_only):
        g = [answer(program, patch.pushed(d, velocity, surroundings_only)) - plain for d in D]
        bend = np.mean([np.sum((g[k] - g[k + 1] * np.hypot(*D[k]) / np.hypot(*D[k + 1])) ** 2) for k in (0, 2)])
        return np.stack([g[1], g[3]], 1) @ per_unit, bend

    M, bend = response(False)
    L, _ = response(True)
    a, b = [answer(program, h) for h in patch.halves(velocity, seed)]
    return np.sum((M - np.eye(2)) ** 2) / 2 * np.sum(typical ** 2) + bend, np.sum((L @ difference) ** 2), np.sum((a - b) ** 2) / 4


def part(job):
    path, windows, idx = job
    program, Z = load(path), np.load(windows)
    o, half = Z["off"], int(Z["half"]) if "half" in Z.files else 32
    A = [Z[k] for k in ("x", "y", "t", "p", "own")]
    patches = [Patch(*(a[o[i]:o[i + 1]].astype(bool if k == 4 else float) for k, a in enumerate(A)), half) for i in idx]
    return idx, np.array([exam(program, q, Z["V"][i], float(Z["vmax"]), Z["dif"][i], int(Z["q"][i])) for q, i in zip(patches, idx)])


def judged_error(terms, Z):
    """Error in pixels per second, mean over patches."""
    e = np.minimum(np.sqrt(np.nan_to_num(terms.sum(1), nan=CAP ** 2)), CAP) / UNIT
    return e.mean(), "pixels per second", {str(r): e[Z["g"] == r].mean().round(2) for r in np.unique(Z["g"])}
