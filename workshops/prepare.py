"""Assemble a workshop as an agent received it: python workshops/prepare.py NAME FOLDER

NAME is one of fluid, events, events_long, spectra, stars, or one of the first four fields with `_usual`.
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent

if __name__ == "__main__":
    if len(sys.argv) != 3 or not (HERE / sys.argv[1]).is_dir():
        sys.exit(__doc__)
    source, target = HERE / sys.argv[1], Path(sys.argv[2]).resolve()
    shutil.copytree(source, target)
    (target / "work").mkdir()
    shutil.copy(HERE / "windows" / f"{sys.argv[1].replace('_usual', '')}.npz", target / "windows_dev.npz")
    task = (target / "task.md").read_text(encoding="utf-8").replace("WORKSHOP: WORKSHOP", f"WORKSHOP: {target}")
    (target / "task.md").write_text(task, encoding="utf-8")
    print("ready:", target)
