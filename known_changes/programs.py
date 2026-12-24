"""Load a measurement program and call it safely."""
import importlib.util

import numpy as np


def load(path):
    """Return the function `estimate` defined in the file at `path`."""
    spec = importlib.util.spec_from_file_location(f"program_{abs(hash(path))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.estimate


def call(program, inputs, size, limit=None):
    """Run `program` on copies of `inputs`. Returns `size` numbers, all nan if the program fails."""
    copies = [x.copy() if isinstance(x, np.ndarray) else x for x in inputs]
    try:
        with np.errstate(all="ignore"):
            answer = np.asarray(program(*copies), float).reshape(size)
    except Exception:
        return np.full(size, np.nan)
    if not np.isfinite(answer).all():
        return np.full(size, np.nan)
    return answer if limit is None else np.clip(answer, -limit, limit)
