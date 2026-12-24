You are the algorithm inventor in a research experiment. Goal: write the best program you can for a measurement that has no ground truth, guided only by a label-free judge.

WORKSHOP: WORKSHOP (Windows, Git Bash available; in Bash write it as "WORKSHOP").

THE MEASUREMENT. Local image velocity from an event camera. A program is a Python file that defines `estimate(x, y, t, p) -> (u, v)`. Inputs are float arrays sorted by time: x, y pixel coordinates relative to the patch centre in [-32, 32), t seconds relative to the middle of the window in [-0.025, 0.025], p polarity +1 or -1. One patch is 64x64 pixels over 50 ms of a real driving recording, about 600 to 16,000 events, sensor noise, several events per edge passage with delayed trailing events, uneven rates, edges entering and leaving. Return the image velocity in pixels per second AT THE CENTRE of the patch (typically 0 to 250, sometimes up to 600). Motion inside a patch is sometimes uneven (a nearby object in front of a distant background). Many patches move slowly, about one pixel or less during the window. Coordinates are usually integers (the pixel grid), but a program must also work for non-integer coordinates.

THE JUDGE prints the judged error (lower is better) per recording or group and its parts: response (everything that moves is pushed by a known extra motion and the answer must change by exactly that), split (two random halves of the world must agree), leak (only events outside the central 32x32 pixels are moved and the answer must not change). It uses no labels.
Run it from the workshop folder:  JUDGE_WORKERS=3 py judge_tool.py work/yourfile.py

STARTING POINT in start/ : six first-round programs (r1_*) and two hand-made ones (h3, h5; h5 is slow). Judged: h3_half_crosscorr 56.62, h5_contrast_max_smooth 17.45, r1_local_plane_covariance 28.27, r1_pair_kernel_newton 23.13, r1_pulse_pair_phase 26.85, r1_radon_projection_lk 20.26, r1_time_surface_slowness 73.15, r1_weak_form_transport 17.03. start_scores.txt has the full reports. Read them first.

RULES
1. Never open, list or search anything outside the workshop folder. Other folders contain reference values and earlier runs; touching them would destroy the experiment. No web access. Put every temporary file into work/ as well, never into a system temp folder or a shared scratchpad.
2. Do not modify judge_tool.py, lib/, windows_dev.npz, start_history.csv, start_scores.txt, history.csv or start/. You may load windows_dev.npz yourself to look at the events (off = start index of every patch, then x, y, t, p).
3. Write every new program as a new, self-contained file in work/ named r<two-digit number>_<idea>.py (r01_, r02_, ...), never overwrite an evaluated file. Allowed imports: numpy, scipy (ndimage, optimize, signal, interpolate, linalg, fft, spatial). Deterministic, no file access, at most about 50 ms per call.
4. You have 24 judge runs and 60 minutes. Use most of both; do not stop early because a few ideas in a row bring nothing. Think about WHY a program loses in a group, then change the idea accordingly. Explore genuinely different ideas in the first half, then refine and combine the best in the second half. Do not write programs that try to recognise or exploit the judge instead of measuring: the programs will later be checked on new recordings and on another camera.
5. Keep a short log in work/log.md: for every program one or two lines with the idea, the judged value and what you learned.
6. The computer is shared with seven other runs: put "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1" in front of every Python command and use at most 3 processes at a time for your own checks.

When finished, write work/final.txt with the three best file names, best first, one per line. Then reply in under 200 words: the best judged values, the idea of the winning program in three sentences, what helped most, what did not help. Do not paste code.
