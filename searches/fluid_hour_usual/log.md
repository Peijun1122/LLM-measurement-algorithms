# log
- r01_s2_bgsub: s2 on A-G, B-G. 0.33440 (s2 0.33615). Background removal alone helps little; worst windows are shear layers through the centre where s2 picks the outer layer.
- r02_centre_candidates: A-G with 4 px high-pass; integer candidates from centre-weighted (s10) normalised correlation map, Fourier-shift window-shift refinement (s8), pick candidate with best centre (s7) correlation. 0.29901. Big gain: keeping support at the centre and testing several peaks beats wide affine models.
- r03_presmooth (Gaussian 0.8 pre-smoothing): 0.31122. Worse: blurring the particle images loses correlation sharpness.
- r04_small_support (refine/score sigma 6): 0.30397. r05_large_support (sigma 10/9): 0.29877. Support size flat between 8 and 10; 6 too noisy.
- r06_affine_centre (affine LK at centre after r02): 0.31923. Worse, mainly in noisy B010/B013: the gradient terms fit noise.
- r07_robust (Cauchy reweighting of residual pixels): 0.29961. No effect.
- r08_more_candidates (peaks from sigma 10 and 6 maps, 35%): 0.29895. r10_highpass25: 0.30536 (worse). r11_clip_particles (6 px local mean, clip <0): 0.29895. Plateau near 0.299; candidate choice is not the limit, finer filtering hurts.
- r09_layer_segment (two-layer local assignment, mean over central 10x10): 0.30340. Worse on the judge: a blend of two layers matches neither in a 24x24 window, and noise triggers spurious blends in B010/B013. Physically it targets the 10x10 mean, the judge cannot reward that.
- r12_symmetric (central-difference: A by -d/2, B by +d/2, forward+backward planes): 0.29863. Marginal gain.
- r13_combo_s10 (clipped particle images + two-map candidates + symmetric refine, sigma 10/9): 0.29834, 122 ms (too slow).
- r14_combo_s9 (same, sigma 9/8): 0.29768, 97 ms (too slow).
- r15_combo_fast (r14, 2 refinement steps per candidate, full refinement of the best two): 0.29769, 48 ms. Same result, within time.
- r16_lk_finish (r15 + symmetric Lucas-Kanade translation finish with spectral derivatives): 0.29743, 66 ms. Best, small gain over peak fit.
Summary: the one big step was r02 (centre-focused support + multiple refined candidates, 0.334 -> 0.299); everything after moved it by < 0.002.
## continuation (runs 17-24)
- r17_local_norm (divide particle images by local rms, sigma 8): 0.29941. Worse; equalising bright and dim regions lets noise in.
- r18_multiscale_lk (LK at sigma 7/9/12 averaged by sandwich variance): 0.29752, 83 ms. No gain; the variance estimate favours the same scale.
- Looked at B010/B013 failures: they are jet shear layers (7 px band beside fluid at rest) crossing the centre; a single translation cannot match both layers in 24x24, so their high mismatch is mostly structural, not a wrong peak.
- r19_layer_mask (drop pixels of the other layer from the final refinement): 0.29797, 116 ms. No gain on the judge.
- r20_centre_choice (choose candidate by sigma 5 correlation): 0.30500. Worse: a tiny window picks noise peaks in dim recordings.
- r21_fast (r16 with fewer iterations and separable phase shifts): 0.29740, 40 ms. Best, and within the time limit.
- r22_fast_score10 (candidate choice sigma 10): 0.29792. Slightly worse.
- r23_mean9 (9 px local mean before clipping): 0.29742. r24_refine8 (refine sigma 8): 0.29741. Both equal to r21 within noise.
Final summary: the decisive step was r02 (centre support + several refined candidates, 0.334 -> 0.299); combining symmetric refinement, clipped particle images, two candidate maps and an LK finish gave another 0.002. The rest of the gap sits in shear-layer windows the judge cannot score below the two-layer limit.
