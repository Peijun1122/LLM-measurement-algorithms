"""From the public recordings to windows and reference values.

Set the environment variable KNOWN_CHANGES_DATA to a folder with the sub-folders jets, dsec, slider, harps and clusters.
In every module `windows` (or `patches`) reads recordings only, and `reference` is called for the comparison only.
"""
import os
from pathlib import Path


def folder(name):
    return Path(os.environ["KNOWN_CHANGES_DATA"]) / name
