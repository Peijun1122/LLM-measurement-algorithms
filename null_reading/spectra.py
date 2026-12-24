"""Null reading for pairs of stellar spectra (metres per second)."""
import numpy as np

from known_changes import spectra
from known_changes.programs import load

from . import reading

LIMIT = spectra.CAP


def states(A, B, atmosphere, w, seed):
    """The lines of the star move back by w in the second spectrum; the lines of the Earth's atmosphere stay in place."""
    b = spectra.move(spectra.star_alone(A, B, atmosphere, w), -w / spectra.STEP) * atmosphere
    return [(A, B), (A, b), (b, A)] + spectra.halves(A, b, 0.0, seed)


def read(path, Z, idx, simple=None):
    program, answers = load(path), []
    for i in idx:
        A, B, T = (Z[k][i].astype(float) for k in "ABT")
        answers.append([[spectra.answer(program, *s, T)] for s in states(A, B, T, float(Z["V"][i]), int(Z["q"][i]))])
    a = np.array(answers)
    return reading(*(a[:, k] for k in range(5)), Z["V"][idx][:, None], LIMIT)
