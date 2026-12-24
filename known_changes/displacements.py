"""Known displacements for a recording, inside the speeds that the recording contains.

All numbers are in units of one pixel per window for images and events, and of one line width (8 km/s) for spectra.
Every displacement comes in two sizes, a part of it and the whole, so that a departure from a linear response shows.
"""
import numpy as np

SMALLEST, LARGEST = 2.4, 3.4


def in_the_plane(velocity, top_speed, rng):
    """Part and whole of a push towards rest, part and whole of a push that turns the direction of motion."""
    speed = float(np.hypot(*velocity))

    def size():
        return rng.uniform(SMALLEST, LARGEST)

    if speed > 1.2:
        to_rest = -min(size(), speed + top_speed) * velocity / speed
        angle = 2 * np.arcsin(min(size() / (2 * speed), np.sin(np.pi / 4))) * rng.choice([-1, 1])
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([c * velocity[0] - s * velocity[1], s * velocity[0] + c * velocity[1]]) - velocity
    else:
        angle = rng.uniform(0, 2 * np.pi)
        a, b = [min(size(), max(top_speed - speed, 0.7)) for _ in range(2)]
        to_rest = a * np.array([np.cos(angle), np.sin(angle)])
        turn = b * np.array([-np.sin(angle), np.cos(angle)]) * rng.choice([-1, 1])
    return [to_rest * rng.uniform(0.35, 0.6), to_rest, turn * rng.uniform(0.35, 0.6), turn]


def along_the_line(velocity, top_speed, rng, unit):
    """Part and whole of a push towards rest, part and whole of a push the other way."""
    sign = -np.sign(velocity) if velocity else rng.choice([-1.0, 1.0])
    speed = abs(velocity)

    def size():
        return rng.uniform(SMALLEST, LARGEST) * unit

    to_rest = sign * min(size(), speed + top_speed)
    away = -sign * min(size(), max(top_speed - speed, 0.7 * unit))
    return [to_rest * rng.uniform(0.35, 0.6), to_rest, away * rng.uniform(0.35, 0.6), away]
