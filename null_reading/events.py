"""Null reading for patches of an event camera (pixels per second)."""
import numpy as np

from known_changes import events
from known_changes.programs import load

from . import reading

LIMIT = events.CAP


def states(patch, w, seed, place):
    """`w` is the velocity that is taken out, in pixels per 50 ms. An event camera reports whole pixels; a random place
    inside the pixel, the same in every state, keeps a program from finding w in the fractional part of the coordinates."""
    r, n = np.random.default_rng(place), len(patch.x)
    x, y = patch.x + r.uniform(-0.5, 0.5, n), patch.y + r.uniform(-0.5, 0.5, n)
    d = events.Patch(x, y, patch.t, patch.p, patch.own, patch.half)

    def away(e):
        return [e[0] - w[0] / events.UNIT * e[2], e[1] - w[1] / events.UNIT * e[2], e[2].copy(), e[3].copy()]
    return [d.read_by_program(d.x, d.y), d.pushed(-w, w, False)] + [away(e) for e in d.halves(w, seed)]


def read(path, Z, idx, simple=None):
    program, o, half = load(path), Z["off"], int(Z["half"])
    A = [Z[k] for k in ("x", "y", "t", "p", "own")]
    answers = []
    for i in idx:
        patch = events.Patch(*(a[o[i]:o[i + 1]].astype(bool if k == 4 else float) for k, a in enumerate(A)), half)
        answers.append([events.answer(program, s) for s in states(patch, Z["V"][i], int(Z["q"][i]), 73000 + int(i))])
    a = np.array(answers)
    return tuple(q / events.UNIT for q in reading(a[:, 0], a[:, 1], None, a[:, 2], a[:, 3], Z["V"][idx], LIMIT))
