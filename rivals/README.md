# Rivals

The best setting of every package and network was chosen with the reference on the same windows, which favours the rival.

| Rival | Version and source | Settings | Input | Script |
|---|---|---|---|---|
| OpenPIV | 0.27.1, pip | 52: window sizes and overlap, passes, normalization, vector validation, smoothing, background removal; includes the default | 256 x 256 pixel crops | `openpiv_settings.py` |
| photutils | 3.1.1, pip | 30: finder threshold, grouping distance, fitted area, passes, sky estimate, free or fixed positions | whole image | `photutils_settings.py` |
| SERVAL | github.com/mzechmeister/serval, its own fitting routine | 28: clipping, degree of the continuum, mask of the Earth's lines, weights | two short spectra, the first night as template | `run_serval.py` |
| RAFT-PIV | the authors' Code Ocean capsule with its four trained models | 16: four models, four ways of preparing the images | 256 x 256 pixel crops | `run_raftpiv.py` |
| E-RAFT | github.com/uzh-rpg/E-RAFT with the published weights | 4: weights for DSEC or MVSEC, 100 or 200 ms of events | 256 x 256 pixels, or the whole sensor of the slider camera | `run_eraft.py` |
| Multi-scale contrast maximization | github.com/tub-rip/event_based_optical_flow | 4: 50 or 100 ms of events, three weights of the smoothness term | 256 x 256 pixels, or the whole sensor of the slider camera | `run_multicm.py` |
| Contrast maximization package | github.com/TimoStoff/events_contrast_maximization | 72: nine objectives, two starts, four patch sizes | up to 64 x 64 pixels | `run_contrast_package.py` |

`recipes` holds the standard recipes of each field as programs with the same interface as the discovered ones. The scripts that
start with `run_` read no reference value. They expect the windows of a test in the layout that their first lines describe.
