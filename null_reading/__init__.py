"""The null reading: the error of a measurement program, read from real recordings without reference values.

A known amount w of the measured quantity is subtracted from a recording, so that almost nothing is left to measure. The
right answer falls by exactly w, whatever it is. A reading combines

    mismatch    answer on the recording - (answer near rest + w)
    halves      half the difference of the answers on two halves of the data near rest
    exchange    half the sum of the answers near rest before and after the two images (or spectra) are exchanged

    reading = sqrt(mismatch^2 + halves^2 + exchange^2)

It has the unit of the measurement. Only means over many recordings are meant to be used.

    fluid       image pairs of a seeded flow; w is a flow field, the median answer of simple programs on a grid
    events      patches of an event camera; every event gets the same random place inside its pixel in all states
    spectra     pairs of stellar spectra
    stars       crowded star fields; a recorded star of known flux takes the place of the unknown one (substitution)
    closed      the reading for a search: the program runs in a process of its own and never holds the known amount
    written_tests   the page of instructions and the tests that large language models wrote from it
"""
import numpy as np


def reading(plain, near_rest, exchanged, half_1, half_2, amount, limit):
    """Reading per recording. Answers have the shape (recordings, components), `amount` too; `limit` caps the result."""
    size = lambda x: np.minimum(np.nan_to_num(np.linalg.norm(x, axis=-1), nan=limit), limit)
    mismatch = size(plain - (near_rest + amount))
    halves = size((half_1 - half_2) / 2)
    exchange = size((near_rest + exchanged) / 2) if exchanged is not None else np.zeros(len(plain))
    return np.minimum(np.sqrt(mismatch ** 2 + halves ** 2 + exchange ** 2), limit), mismatch, halves, exchange
