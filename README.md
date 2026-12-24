<div align="center">

## Label-free error estimation for scientific software written by large language models

Peijun Shi<sup>1,2</sup>, Yiyi Zhang<sup>3</sup>, Chee-Onn Chow<sup>2</sup>, Wei Ru Wong<sup>2</sup>

<sup>1</sup>Guangxi Clean Energy Technology Innovation Center<br>
<sup>2</sup>Universiti Malaya<br>
<sup>3</sup>Guangxi University

</div>

## Overview

Large language models (LLMs) write scientific software faster than anyone can verify it. Nobody knows the right answer for most
recordings, and programs that agree can be wrong together. The null reading scores a measurement program on unlabelled recordings.
A known amount of the measured quantity is taken out of a recording and the program runs again. Between its two answers the unknown
truth cancels, and the mismatch, together with the error on the small remainder, gives the error of the program in the unit of the
measurement. This repository holds the code of the reading for particle images, event cameras, stellar spectra and crowded star
fields, the tests that LLMs wrote for sugar solutions and stereo cameras, every program with its errors and readings, and the
searches that the reading guided.

## Contents

| Folder | What it holds |
|---|---|
| `null_reading` | The reading for four measurements, a command to read your own program, `paper_numbers.py`, `shared_errors.py` and `figures`, which recompute the numbers and draw the figures of the paper |
| `null_reading/data` | Error, reading, usual score and distance to consensus of every program on every recording, and the signed errors in `errors.npz` |
| `null_reading/closed` | The open and the closed protocol of the score that guided searches, and `both_protocols.py`, which reads the programs that the searches handed over under both |
| `null_reading/written_tests` | The instructions, the tests that LLMs wrote from them for sugar solutions, stereo cameras and the pitch of a voice, and the programs that they were applied to |
| `searches` | Every search: the programs, their scores and what the model was sent and answered. `guided_*` are the searches under different guides, `attack_*` those that were told to lower the reading by any means, the others are the earlier searches whose programs the readings were compared on. `index.csv` and `index_guided.csv` list them |
| `known_changes` | The changes of recordings that the reading uses, the usual scores of the fields and the earlier score that guided the earlier searches |
| `recordings` | Code that turns the public recordings into windows and reference values |
| `workshops` | The folders that the LLMs received in the earlier searches, with starting programs and unlabelled windows |
| `rivals` | Settings of the established tools |
| `tests` | Errors of the earlier searches on their own test recordings |

## Try it

Python 3.11 or later with numpy and scipy is enough.

```
pip install numpy scipy
python null_reading/paper_numbers.py
python null_reading/shared_errors.py
python -m null_reading spectra workshops/windows/spectra.npz workshops/spectra/start/h4_template_clipped.py
python -m null_reading fluid workshops/windows/final_fluid.npz searches/fluid_1/programs/r15_exact_gradient_fast.py --every 20
python -m null_reading events workshops/windows/final_events.npz workshops/events/start/r1_pair_kernel_newton.py --every 20
python -m null_reading stars workshops/windows/stars.npz workshops/stars/start/h2_profile_fit.py
```

The first command after the installation prints the agreement of readings and errors and the choice of programs. The second prints
how the errors of programs from separate searches correlate and what other label-free estimators see.
`python null_reading/figures/make_figures.py` draws Figs. 2 to 5 and the Extended Data figures (matplotlib is needed). The others read
the error of single programs on unlabelled recordings.

## Read your own software

Wrap the software in a file that defines `estimate` with the inputs listed in `known_changes/__init__.py` and run the same command
on your own unlabelled windows. For a new measurement, give an LLM `null_reading/written_tests/instructions.md`, a description
of the measurement, some sample recordings and three textbook programs. `kit.py` in the same folder calls a program and takes the reading.

## Recordings

All recordings are public. `workshops/windows` holds short excerpts of them, and each excerpt keeps the licence of its source.

| Field | Source | Excerpts | Licence of the source |
|---|---|---|---|
| Fluid flow | 4TU.ResearchData, doi 10.4121/13663376, 10.4121/13649885, 10.4121/13341842 (Neal, Smith and Sciacchitano) | `fluid.npz`, `final_fluid.npz` | CC0 |
| Event cameras | DSEC, dsec.ifi.uzh.ch (Gehrig et al., 2021) | `events.npz`, `events_long.npz`, `final_events.npz` | CC BY-SA 4.0 |
| Event cameras, second camera | The Event Camera Dataset, rpg.ifi.uzh.ch/davis_data.html (Mueggler et al., 2017) | `final_events.npz` | CC BY-NC-SA 3.0 |
| Stellar spectra | ESO Science Archive Facility, HARPS; the files are listed in `recordings/spectra.json` | `spectra.npz` | CC BY 4.0 |
| Star fields | Pan-STARRS1 image archive at MAST, and the catalogues of the ACS Survey of Galactic Globular Clusters | `stars.npz` | public archive, see its data-use terms |
| Sugar solutions | Zenodo, doi 10.5281/zenodo.10779223 (Georgiev et al., 2024) | none; `recordings/sugar.py` prepares them | CC BY 4.0 |
| Stereo images | ETH3D low-resolution two-view benchmark, eth3d.net (Schöps et al., 2017) | none; `recordings/stereo.py` prepares them | see the source |

The spectra are based on data obtained from the ESO Science Archive Facility. The star fields use data of the Pan-STARRS1
Surveys (PS1) and the PS1 public science archive.

## Transcripts

A transcript holds the task, the words of the model, its tool calls and their results. The context that the agent software adds
on its own was left out because it holds personal settings. Folder names of the computer were replaced by `WORKSHOP`, `PROJECT`
and `HOME`.

## License

Apache License 2.0 for the code, see `LICENSE`. The excerpts of recordings in `workshops/windows` keep the licences of their
sources listed above.

## Citation

See `CITATION.cff`.
