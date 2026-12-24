"""Null reading for image pairs of a seeded flow (pixels)."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter

from known_changes import fluid
from known_changes.programs import load

from . import reading

LIMIT = 2.0
GRID = np.arange(-16, 17, 8)                    # 5 x 5 places, 8 pixels apart
CENTRE = (fluid.SIZE - 1) / 2
Y, X = np.mgrid[:fluid.SIZE, :fluid.SIZE] - CENTRE


def flow_on_grid(A, B, background, programs):
    """Median answer of simple programs at 5 x 5 places around the centre."""
    def at(dx, dy):
        moved = [np.roll(q, (-dy, -dx), (0, 1)) for q in (A, B, background)]
        return np.nanmedian([fluid.answer(p, *moved) for p in programs], 0)
    return np.array([[at(dx, dy) for dx in GRID] for dy in GRID])


def smooth(w):
    """A smooth flow field on the whole window from the 5 x 5 vectors, constant beyond the grid."""
    out = []
    for c in (0, 1):
        v = w[..., c]
        typical = median_filter(v, 3)
        v = gaussian_filter(np.where(np.abs(v - typical) > 1.0, typical, v), 0.6)
        places = [np.clip(Y / 8 + 2, 0, 4), np.clip(X / 8 + 2, 0, 4)]
        out.append(gaussian_filter(map_coordinates(v, places, order=1), 3.0))
    return out


def carry(image, fixed, flow, share):
    """Move an image by `share` of the flow; the pattern that belongs to the camera stays in place."""
    places = [Y + CENTRE + share * flow[1], X + CENTRE + share * flow[0]]
    return map_coordinates(image - fixed, places, order=3, mode="nearest") + fixed


def states(A, B, fixed, background, flow, seed):
    """The five recordings that a program is asked for, and the known amount at the place of the measurement."""
    m = fluid.SIZE // 2
    amount = np.array([q[m - 1:m + 1, m - 1:m + 1].mean() for q in flow])
    a, b = carry(A, fixed, flow, -0.5), carry(B, fixed, flow, 0.5)
    h = fluid.halves(a, b, background, np.zeros(2), seed)
    return [(A, B), (a, b), (b, a), h[0], h[1]], amount


def read(path, Z, idx, simple):
    program, simple = load(path), [load(p) for p in simple]
    answers, amounts = [], []
    for i in idx:
        A, B, F, G = (Z[k][i].astype(float) for k in "ABFG")
        S, w = states(A, B, F, G, smooth(flow_on_grid(A, B, G, simple)), int(Z["q"][i]))
        answers.append([fluid.answer(program, *s, G) for s in S])
        amounts.append(w)
    a = np.array(answers)
    return reading(*(a[:, k] for k in range(5)), np.array(amounts), LIMIT)
