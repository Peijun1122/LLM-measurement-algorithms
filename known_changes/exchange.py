"""The exchange check of the offset.

    python -m known_changes.exchange fluid windows.npz program.py

A program that measures motion has to reverse its answer when the two recordings are exchanged: the two images, the two
nights or, for events, the direction of time together with the polarity. Half the sum of the two answers estimates the part
of the answer that does not depend on the motion, if the exchanged recording is as likely as the original. No reference is
read. The field is one of fluid, events, spectra. The environment variable JUDGE_WORKERS sets the number of processes.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import events, fluid, spectra
from .programs import call, load

UNIT = {"fluid": "px", "events": "px/s", "spectra": "m/s"}


def part(job):
    field, path, windows, idx = job
    program, Z = load(path), np.load(windows)
    out = []
    for i in idx:
        if field == "fluid":
            A, B, G = (fluid.read_by_program(Z[k][i].astype(float)) for k in "ABG")
            pair = call(program, [A, B, G], 2, limit=24), call(program, [B, A, G], 2, limit=24)
        elif field == "spectra":
            A, B, T = (spectra.read_by_program(Z[k][i].astype(float)) for k in "ABT")
            pair = call(program, [A, B, T], 1), call(program, [B, A, T], 1)
        else:
            s = slice(Z["off"][i], Z["off"][i + 1])
            patch = events.Patch(*(Z[k][s].astype(float) for k in "xytp"), Z["own"][s].astype(bool), int(Z["half"]) if "half" in Z.files else 32)
            x, y, t, p = patch.read_by_program(patch.x, patch.y)
            back = np.argsort(-t, kind="stable")
            pair = call(program, [x, y, t, p], 2, limit=2000), call(program, [x[back], y[back], -t[back], -p[back]], 2, limit=2000)
        out.append(np.concatenate(pair))
    return idx, np.array(out)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in UNIT:
        sys.exit(__doc__)
    field, windows, path = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
    n = len(np.load(windows)["g"])
    blocks = [b for b in (np.arange(n)[k::16] for k in range(16)) if len(b)]
    answers = np.zeros((n, 2 if field == "spectra" else 4))
    with ProcessPoolExecutor(int(os.environ.get("JUDGE_WORKERS", "4"))) as pool:
        for idx, values in pool.map(part, [(field, path, windows, b) for b in blocks]):
            answers[idx] = values
    size = answers.shape[1] // 2
    answers = answers[np.isfinite(answers).all(1)]
    half_sum = (answers[:, :size] + answers[:, size:]) / 2
    mean, error = half_sum.mean(0), half_sum.std(0, ddof=1) / np.sqrt(len(half_sum))
    print(f"{os.path.basename(path)}: {len(half_sum)} windows, half sum of the two answers " + ", ".join(f"{m:+.4g} +- {e:.2g}" for m, e in zip(mean, error)) + f" {UNIT[field]}; "
          f"largest {np.abs(half_sum).max():.3g}, mean size of an answer {np.linalg.norm(answers[:, :size], axis=1).mean():.4g}")
