"""python -m null_reading FIELD WINDOWS.npz PROGRAM.py [--every N] [--simple P1.py P2.py ..]

Reads the error of a program on unlabelled recordings and prints the mean reading and its parts. FIELD is fluid, events,
spectra or stars. For fluid, the flow that is taken out is the median answer of the programs after --simple (by default
the three starting programs of workshops/fluid/start)."""
import argparse
import glob
import os
import time

import numpy as np

from . import events, fluid, spectra, stars

UNIT = dict(fluid="pixels", events="pixels per second", spectra="m/s", stars="of the flux")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("field", choices=UNIT)
    p.add_argument("windows")
    p.add_argument("program")
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--simple", nargs="*")
    a = p.parse_args()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    simple = a.simple or sorted(glob.glob(os.path.join(here, "workshops", "fluid", "start", "*.py")))
    Z = np.load(a.windows)
    Z = {k: Z[k] for k in Z.files}
    n = len(Z["off"]) - 1 if a.field == "events" else len(Z["g"])
    idx, t = np.arange(0, n, a.every), time.time()
    r, m, h, x = dict(fluid=fluid, events=events, spectra=spectra, stars=stars)[a.field].read(a.program, Z, idx, simple)
    parts = "" if a.field == "stars" else f"   mismatch {np.nanmean(m):.4g}, halves {np.nanmean(h):.4g}, exchange {np.nanmean(x):.4g}"
    print(f"{os.path.basename(a.program)}: reading {np.nanmean(r):.4g} {UNIT[a.field]} on {len(idx)} recordings{parts}   ({time.time() - t:.0f} s)")
