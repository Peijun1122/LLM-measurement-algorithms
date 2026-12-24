"""Judge programs from the command line.

    python -m known_changes fluid windows.npz program.py [program2.py ...]     judged error from known changes
    python -m known_changes fluid windows.npz program.py --usual               the usual score of the field
    python -m known_changes fluid windows.npz program.py --final               the final exam (fluid and events)

The field is one of fluid, events, spectra, stars. The environment variable JUDGE_WORKERS sets the number of processes.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

import numpy as np

from . import final, usual

if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a not in ("--usual", "--final")]
    if len(arguments) < 3:
        sys.exit(__doc__)
    field, windows, paths = arguments[0], os.path.abspath(arguments[1]), [os.path.abspath(p) for p in arguments[2:]]
    Z = np.load(windows)
    blocks = [np.arange(len(Z["g"]))[k::24] for k in range(24)]
    blocks = [b for b in blocks if len(b)]
    with ProcessPoolExecutor(int(os.environ.get("JUDGE_WORKERS", "4"))) as pool:
        for path in paths:
            if "--usual" in sys.argv:
                results = list(pool.map(usual.part, [(field, path, windows, b) for b in blocks]))
            elif "--final" in sys.argv:
                results = list(pool.map(final.part, [(field, path, windows, b) for b in blocks]))
            else:
                exam = import_module(f"known_changes.{field}")
                results = list(pool.map(exam.part, [(path, windows, b) for b in blocks]))
            table = np.zeros((len(Z["g"]), *results[0][1].shape[1:]))
            for idx, values in results:
                table[idx] = values
            if "--usual" in sys.argv:
                score, parts = usual.total(table, Z)
                print(f"{os.path.basename(path)}: usual score {score:.5f}   {parts}", flush=True)
            elif "--final" in sys.argv:
                error, unit, parts = final.judged_error(field, table, Z)
                print(f"{os.path.basename(path)}: final exam {error:.4g} {unit}   {parts}", flush=True)
            else:
                error, unit, parts = exam.judged_error(table, Z)
                print(f"{os.path.basename(path)}: judged error {error:.4g} {unit}   {parts}", flush=True)
