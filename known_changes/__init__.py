"""Judged error of measurement programs from known changes, without labels.

A measurement program is a Python file that defines `estimate(...)`. Each module holds the exam of one field:

    fluid     image pairs of a seeded flow         estimate(A, B, background) -> (u, v)   pixels
    events    patches of an event camera           estimate(x, y, t, p) -> (u, v)         pixels per second
    spectra   pairs of stellar spectra             estimate(A, B, atmosphere) -> v        metres per second
    stars     stamps of a crowded star field       estimate(stamp, profile, noise) -> f   image counts

`usual` holds the label-free scores that these fields normally use. `final` holds the final exam for image pairs and
event patches, which chooses among the champions of finished searches.
"""
