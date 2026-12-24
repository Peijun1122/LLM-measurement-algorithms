# Log (my own check chk.py = 2 global pushes, 2 outer pushes, 1 split; it gave 3.71 for s4 vs judge 3.69)

- r01_centre_cmax: s4-style analytic Newton, unnormalised contrast in a compact centre window (8/16 px), 200 ms. chk 5.49. Unnormalised contrast drifts to velocities that sweep more events into the travelling window.
- r02_centre_norm: normalised contrast (minus self term, / weight^2), finite-difference Newton, centre window only. chk 11.1. Centre alone suffers from aperture (follows outer events along the edge) and from sparse centres.
- r03/r04/r05: three nested windows (48/28/16 px) chained wide->narrow + per-scale sandwich covariance + fusion. chk 8.8. Chain inherits the wide basin when the centre object moves differently (patch 22: centre -50, surroundings -200). Nearest-cell splatting on a 1/3 px grid is as good as bilinear and faster.
- r06/r07: multi-start for the centre window (correlation peaks + wide answer), best centre contrast wins. chk 5.6/6.2: fixes 22, but candidates from a static centre correlation map are unstable under pushes (103, 13): response errors.
- r08: fusion per eigen-direction of the centre covariance (the matrix-gain form extrapolated wildly when both windows had aperture). chk 5.51.
- r09_comoving_map: centre correlation map computed in the frame moving with the wide answer (Fourier phase shift of the slices) -> candidates move exactly with the scene. chk 4.28 (111 alone = 100: textureless centre; split outliers in slow patches 48, 70, 13).
- JUDGE r09_comoving_map: 3.31 (279 ms under heavy load). Better than s4 (3.69).
- r10_fast: speed cuts (1 final start, 1/2 px cells) chk 5.50 - choosing the centre basin from a coarse screening alone is unreliable.
- r11_keep_basin (centre keeps the wide basin unless 5% better), r12_cov_wide (covariance from a 12 px/s baseline curvature: aperture directions get honest variance), r13_anchor (damping anchored at the start + other basin only if well determined), r14_wide_comove (bilinear slice binning, co-moving wide start), r15/r16 speed. chk 5.05/4.22/4.43/3.90/4.02.
- JUDGE r16_speed2: 4.46 (95.6 ms). Worse than r09: more leak in zurich_20 / uneven. The extra caution (wide-baseline covariance, anchor) leans more on the wide window -> more leak; also bulk response got worse.
- Built chk2/chk3/chk4: pushes like the judge's description (towards rest + turn, half pushes for non-linearity), 2 or 4 random replicates per patch. Single-draw checks were too noisy (one flip = 0.5 on the mean). chk4 ranks: r09 4.16, r17 4.40, r22 4.60 - same order as the judge.
- JUDGE r17_wide_fixpoint: 4.70 (209 ms). r17 = r16 + 2 co-moving map iterations. Confirms: r12/r13 changes hurt in the judge.
- r18 (free wide Newton) 4.64 chk3, r19 (middle window as fallback) 4.14, r20 (centre only, soft choice, no fusion) 4.79 chk3: leak almost gone (uneven 4.8) but response errors in bulk (flat directions inherit a start that does not move exactly with the scene). r21/r23 soft blending between basins: worse (blends far basins, 5.98).
- r22_switch: consolidated with switches, r09 choices + speed -> chk4 4.60; bulk (patches <=10) 2.20 vs r09 1.92: the coarser cells / fewer steps cost response precision. r24_converge (finer cells, Newton to convergence) chk4 4.31, bulk 1.98.
- Found why starts are not equivariant: correlation maps sampled bilinearly on 2 px cells have kinks at the cells, so peaks snap. r25: exact Fourier-evaluated correlation + Newton on the relative velocity, iterated to a fixed point: start moves with a pushed scene to 0.2-0.3 px/s (was 3-6 px/s).
- r25_fourier_start chk4 4.40 (bulk unchanged): the start was not the source of bulk response errors.
- r26 (covariance curvature re-measured at the final point), r27 (drop centre starts within 30 px/s of the wide answer, anchored centre). Traced one patch: starts differing by 0.04 px/s ended 9 px/s apart -> the contrast with nearest-cell splatting and count-dependent thinning is not smooth in the velocity; in flat directions Newton paths amplify that.
- r28_smooth: bilinear splat, double precision, power-of-two thinning -> pushed copies give identical answers to 0.01 px/s (perfect equivariance on the traced patches), but 374 ms. r29_smooth_fast: coarser cells, fewer steps, float32 FFT, still equivariant: chk4 3.71 (best so far; r09 4.16).
- r30_wwfirst (centre basin from the wide answer kept unless another start ends >30 px/s away and higher): chk4 4.99, split blow-ups (58, 56) - worse. Note: r25..r29 did not actually use the Fourier fixed-point start (edit had not matched); r32 = r29 with it.
- JUDGE r32_r29fix: 3.58 (180 ms). Second best judged; zurich_18 response 8.4.
- r33_analytic: Newton with analytic gradient/Hessian (images of a, a t, a t^2 per polarity, bilinear splat, window weights frozen per step) instead of 6-point differences; spectra of co-moving slices cached and cut to the low frequencies. 106 ms (s4 54 on the same machine). chk4 3.01 - clearly best so far (converges properly, equivariant).
- JUDGE r34_eqcand: 2.63 (118.8 ms) - best. r34 = r33 with centre starts only from the wide answer and the co-moving centre map (dropped the static-map peaks, which do not move with the scene). chk4 2.77.
- r34 variants on chk4: fusion allowance BIAS 8: 3.13, 15: 2.77, 25: 2.60, 45: 2.62, 1000 (no fusion): 2.54 -> trust the centre more. Centre window 6/14 px: 3.80 (much worse), 10/19: 2.58 (lower split, more response). Kept 8/16 (closer to the 16x16 target).
- r35_bias30: chk4 2.58. Remaining worst are split flips to a poorly determined second basin (116, 13).
- r36_altsd (other basin must be well determined, std < 8): chk4 2.62 - no gain.
- JUDGE r35_bias30: 2.50 (105 ms) - best; split now the largest part.
- r35 + DAMP 0.15: chk4 3.01; DAMP 0.02: 2.39; no anchor: 2.48 (response up); more events in the final centre step: 2.56 (no gain).
- JUDGE r38_damp02 (DAMP 0.02): 2.23 (118 ms) - best.
- r38 variants chk4: DAMP 0.008 2.38, BIAS 60 2.46, final smoothing 1.0 px 2.71, 0.6 px 2.29 (sharper helps).
- chk4: final 0.5 px 2.27, 0.8->0.6 px 2.24. JUDGE r39_sharp (final 0.8->0.6 px on 0.4 px cells): 1.95 (82 ms) - best.
- r39 chk4: wide window refined further to 1.0 px smoothing: 2.06 (response 0.4) but 160 ms; centre window 9/17: 2.95 (worse).
- chk4 wide refined to 1.0 px on 0.75 px cells: 2.12. JUDGE r40_widesharp: 1.82 (111 ms) - best.
- r40 chk4 2.12; NTOP 5 same; sharper screening 2.11; r41_tieblend (logistic blend of near-tie basins) 2.16 - no gain.
- r42_altsd on r40 (poorly determined other basin rejected, std<10): chk4 2.22 - no gain.
- r40 chk4 variants: KAPPA 3 2.15, wide window 20/40 2.05, centre 6/16 2.90 (centre taper shape matters a lot), NTOT 150k 2.10.
- JUDGE r43_wide40 (wide window 20/40): 1.66 (105 ms) - best.
- r43 chk4 2.05; wide 16/32: 1.99; 14/36: 2.06; NTOT 150k: 1.96.
- JUDGE r44_wide32 (wide 16/32, 150k events): 1.64 (83 ms).
- r44 chk4 1.91; centre 10/16: 2.13, 8/18: 2.02 (less split, more leak); 16k events at the end 1.88.
- r45_fartrust (centre answer >30 px/s from the wide one must be well determined, std<10 fading to 20, else wide): chk4 1.82 (13 fixed; 112 worse).
- JUDGE r45_fartrust: 1.76 (92 ms) - not better than r44 in the judge (more leak in zurich_20); keep r44 line.
- JUDGE r46_final (r44 + 16k events at the end + guards for <100 events and >1500 px/s): 1.60 (94 ms) - best.
- r46 chk4 1.88; screening with 6k events 1.88; wide final step 10k events 1.86; BIAS 45 1.86 (plateau). r47_timeweight (event weight 1-0.5(t/0.1)^2, for motion that changes within the 200 ms): chk4 1.89 - no cost.
- JUDGE r47_timeweight: 1.67 (115 ms); within noise of r46, one uneven patch worse.
- JUDGE r48_combo (r46 + BIAS 45 + 10k wide events): 1.60 (106 ms) - ties r46.
- r49_edgefade (fade events near the patch border): chk4 identical to r48 (1.86) - windows rarely reach the border; dropped.
- r50_wideanchor (wide refinement anchored too): chk4 1.91 (r48 1.86). Found: thinning of patches >150k events used threshold NTOT/size, size changes with the crop of a pushed copy -> r51 uses a power-of-two fraction.
- r51_thin2: chk4 1.82, response 0.1 (pushed copies now give identical answers on the traced fast patch).
- JUDGE r51_thin2: 1.53 (63 ms) - best; response ~0 everywhere, split ~2 is what is left.
- r52_fartrust2 (far centre answer needs std<12, far>40): chk4 1.84 - no gain (trades patch 13 for leak in 112); dropped.
- JUDGE r53_tw (r51 + time weight 1-0.4(t/0.1)^2): 1.66 (75 ms) - costs ~0.1 again (one uneven patch); dropped.
- r51 chk4 variants: BIAS 30 1.82, DAMP 0.03 1.82, final smoothing 0.5 px 1.79 (plateau).
- JUDGE r54_sharp05 (final smoothing 0.5 px): 1.48 (96 ms) - best.
- JUDGE r55_sharp04 (final smoothing 0.4 px on 0.3 px cells): 1.55 (137 ms) - sharper than 0.5 px no longer helps and is slower.
- Stopped after 19 judge runs: the last changes are within the judge's noise. Final choice r54_sharp05 (1.48), then r51_thin2 (1.53), r55_sharp04 (1.55).
## What mattered (in order)
1. Exact equivariance: every step must move exactly with a pushed copy of the events - smooth contrast (bilinear splat), analytic Newton run to convergence, starts from an exactly evaluated (Fourier) co-moving correlation peak, thinning by a timestamp hash with power-of-two fractions. Response error went from ~5 to ~0.
2. Centre-only decision (8/16 px travelling window over the full 200 ms) with only weak fusion to a 16/32 px window: leak low.
3. Sharper final smoothing (0.5 px) and light damping (2%) anchored at the start.
Did not help: soft blending of basins, rules that reject far/uncertain centre basins, time weighting (costs ~0.1), smaller/other centre taper shapes, more events.
