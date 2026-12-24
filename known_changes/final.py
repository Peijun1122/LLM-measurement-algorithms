"""The final exam for image pairs and event patches. It chooses among the champions of finished searches.

It asks the questions of the judge that guided the searches, with two differences that no search has seen:

1. The place of the centre in the second image (for events: which events belong to the centre) and the motion of the
   masks that divide a recording into halves follow the median answer of the starting programs. The judge of the
   searches followed the answer of the program under test, so a program that consistently measured the wrong group of
   particles was examined on that group.
2. A fourth question. The surroundings are changed by a known rotation, shear or stretch about the centre. The velocity
   at the centre is the same before and after, so the answer has to stay.

    python -m known_changes fluid windows.npz program.py --final
    python -m known_changes events windows.npz program.py --final
"""
import numpy as np
from scipy.ndimage import map_coordinates

from . import displacements, events, fluid
from .programs import load

EDGE = (0.75, 1.5)      # added displacement in pixels (events: pixels per window) at 12 (events: 16) pixels from the centre


def gradients(seed, radius):
    """A rotation, a shear and a stretch, each in two sizes, with random sense and orientation."""
    rng, out = np.random.default_rng(seed + 4242), []
    for kind in ("rotation", "shear", "stretch"):
        for edge in EDGE:
            s = edge / radius * rng.choice([-1, 1])
            angle = rng.uniform(0, np.pi)
            Q = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            out.append({"rotation": np.array([[0, -s], [s, 0]]), "shear": Q @ np.array([[0, s], [0, 0]]) @ Q.T,
                        "stretch": Q @ np.array([[s, 0], [0, -s]]) @ Q.T}[kind])
    return out


def warped(image, G, typical):
    """The image displaced by the field G (r - centre - typical), with a cubic spline."""
    y, x = np.mgrid[:fluid.SIZE, :fluid.SIZE].astype(float)
    c = (fluid.SIZE - 1) / 2
    X, Y = x - c - typical[0], y - c - typical[1]
    return map_coordinates(image, [y - G[1, 0] * X - G[1, 1] * Y, x - G[0, 0] * X - G[0, 1] * Y], order=3, mode="nearest")


def exam_images(program, A, B, fixed, background, typical, top_speed, difference, seed):
    """One window: the plain answer (2), response and leak for each of the three ways (6), split, gradient."""
    def answer(a, b):
        return fluid.answer(program, a, b, background)

    plain = answer(A, B)
    lo, hi = fluid.SIZE // 2 - fluid.INNER // 2, fluid.SIZE // 2 + fluid.INNER // 2
    centre = np.zeros((fluid.SIZE, fluid.SIZE), bool)
    centre[lo:hi, lo:hi] = True
    centre = fluid.follow(centre, typical)
    a, b = [answer(*pair) for pair in fluid.halves(A, B, background, typical, seed)]
    split = np.sum((a - b) ** 2) / 4
    gradient = np.mean([np.sum((answer(A, warped(B - fixed, G, typical) + fixed) - plain) ** 2) for G in gradients(seed, 12)])
    out = []
    for way in range(3):
        D = displacements.in_the_plane(typical, top_speed, np.random.default_rng(seed + 77))
        response, leak = [], []
        for d in fluid.whole_pixels(D) if way == 2 else D:
            pushed = fluid.move(B - fixed, d, way) + fixed
            all_moved = answer(A, pushed) - plain
            around_moved = answer(A, np.where(centre, B, pushed)) - plain
            response.append(np.sum((all_moved - d) ** 2) / np.sum(d ** 2) * np.sum(typical ** 2))
            leak.append(np.sum(around_moved ** 2) / np.sum(d ** 2) * np.sum(difference ** 2))
        out += [np.mean(response), np.mean(leak)]
    return [*plain, *out, split, gradient]


def with_gradient(patch, G, typical):
    """Events of a steady flow with the added velocity G r: a feature at r at time t has moved by (G r) t - G v t^2 / 2."""
    tau = patch.t / events.UNIT
    dx = (G[0, 0] * patch.x + G[0, 1] * patch.y) * tau - (G[0, 0] * typical[0] + G[0, 1] * typical[1]) * tau ** 2 / 2
    dy = (G[1, 0] * patch.x + G[1, 1] * patch.y) * tau - (G[1, 0] * typical[0] + G[1, 1] * typical[1]) * tau ** 2 / 2
    return patch.read_by_program(np.where(patch.own, patch.x, patch.x + dx), np.where(patch.own, patch.y, patch.y + dy))


def exam_events(program, patch, typical, top_speed, difference, seed):
    """One patch: the plain answer (2), then response, leak, split and gradient."""
    plain = events.answer(program, patch.read_by_program(patch.x, patch.y))
    D = displacements.in_the_plane(typical, top_speed, np.random.default_rng(seed + 77))
    per_unit = np.linalg.inv(np.stack([D[1], D[3]], 1))

    def response(surroundings_only):
        g = [events.answer(program, patch.pushed(d, typical, surroundings_only)) - plain for d in D]
        bend = np.mean([np.sum((g[k] - g[k + 1] * np.hypot(*D[k]) / np.hypot(*D[k + 1])) ** 2) for k in (0, 2)])
        return np.stack([g[1], g[3]], 1) @ per_unit, bend

    M, bend = response(False)
    L, _ = response(True)
    a, b = [events.answer(program, h) for h in patch.halves(typical, seed)]
    gradient = np.mean([np.sum((events.answer(program, with_gradient(patch, G, typical)) - plain) ** 2) for G in gradients(seed, 16)])
    return [*plain, np.sum((M - np.eye(2)) ** 2) / 2 * np.sum(typical ** 2) + bend, np.sum((L @ difference) ** 2), np.sum((a - b) ** 2) / 4, gradient]


def part(job):
    field, path, windows, idx = job
    program, Z = load(path), np.load(windows)
    if field == "fluid":
        return idx, np.array([exam_images(program, *(Z[k][i].astype(float) for k in "ABFG"), Z["V"][i], float(Z["vmax"][i]), Z["dif"][i], int(Z["q"][i])) for i in idx])
    o, half, top = Z["off"], int(Z["half"]) if "half" in Z.files else 32, Z["vmax"]
    A = [Z[k] for k in ("x", "y", "t", "p", "own")]
    out = []
    for i in idx:
        patch = events.Patch(*(a[o[i]:o[i + 1]].astype(bool if k == 4 else float) for k, a in enumerate(A)), half)
        out.append(exam_events(program, patch, Z["V"][i], float(top[i] if top.ndim else top), Z["dif"][i], int(Z["q"][i])))
    return idx, np.array(out)


def judged_error(field, terms, Z, fourth_question=True):
    """Error of the final exam: pixels (worst of three ways, mean over recordings) or pixels per second (mean over patches)."""
    if field == "fluid":
        by_way = []
        for w in range(3):
            e2 = terms[:, 2 + 2 * w] + terms[:, 3 + 2 * w] + terms[:, 8] + (terms[:, 9] if fourth_question else 0)
            e = np.minimum(np.sqrt(np.nan_to_num(e2, nan=fluid.CAP ** 2)), fluid.CAP)
            by_way.append(np.mean([e[Z["g"] == r].mean() for r in np.unique(Z["g"])]))
        return max(by_way), "pixels", dict(zip(fluid.WAYS, np.round(by_way, 4)))
    e2 = terms[:, 2] + terms[:, 3] + terms[:, 4] + (terms[:, 5] if fourth_question else 0)
    e = np.minimum(np.sqrt(np.nan_to_num(e2, nan=events.CAP ** 2)), events.CAP) / events.UNIT
    return float(e.mean()), "pixels per second", {str(r): e[Z["g"] == r].mean().round(2) for r in np.unique(Z["g"])}
