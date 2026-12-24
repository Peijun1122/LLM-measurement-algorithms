# Log (judged error, lower is better; starting best s4 = 0.1820)

Local check: work/evalloc.py and work/exp.py reproduce the judged error exactly (estimate on the four F stamps per window), so most screening is done locally.

Findings before the first program:
- The injected stars are real stars cut within r < 11 px, normalised like P; on average their shape equals P (median broadening ~0), but single stamps vary (Laplacian coefficient IQR about +-0.07 px^2 in cluster 2, up to +0.4 for some bright stars).
- 25% of the total error comes from 4.5% of stamps that are capped (answer > 2x light): faint injected stars on which the peak finder sits on a brighter unresolved blob. 91% of all errors > 0.5 are over-estimates. Nothing in the stamp separates them.
- Errors of very different estimators (h2, s4, GLS) correlate at 0.89: most of the error is the crowded sky under the star (confusion), shared by every reasonable linear weight.

| file | idea | judged | learned |
|---|---|---|---|
| r01_scene_fit_shape_terms.py | all stars fitted in 23x23 with plane; central star optionally with second-derivative (shape) terms; final version with the centre fixed and shape terms off | 0.2005 | free centre and shape terms raise the crowded bias (to +0.2..+0.37 locally, 0.25 judged-equivalent): flexibility lets neighbours' light flow into the central star. A big plane background over 23x23 is worse than a local constant. |
| r02_mismatch_aware_clean_adaptive_gls.py | s4-type cleaning with detection noise including ALPHA x model (bright-star cores no longer create false neighbours) and a prior-held broadening term; final GLS in 9x9 with crowding level c measured on the stamp (MAD of the cleaned ring) and a small broadening term | 0.1763 | bright stars improve (0.168 -> 0.157); a large broadening freedom (KAPPA_G 0.1-0.2) helps single broad bright stars but lets crowding in (crowded third 0.31 -> 0.34). Self-measured c is only marginally better than a fixed c. |
| r03_joint_whitened_fit.py (not judged) | neighbours inside the 11x11 box fitted jointly with the centre under the crowding covariance instead of pre-subtracted | local 0.1757 | joint vs pre-subtracted makes no difference. |
| r04_less_cleaning_joint_fit.py | r03 with fewer neighbours removed (SNR > 6, > 2.5 px from centre) | 0.1724 (138 ms on the loaded machine) | removing only clear neighbours is better; faint ones are better treated as crowding covariance. Linearised position freedom: no effect. |
| r05_robust_inflated_gls.py (judge run aborted, too slow) | no neighbour search; pixels with large residuals get inflated variance (IRLS) | local 0.1983 | worse; explicit cleaning of clear neighbours is needed. |
| r06_core_error_term.py | r04 (FFT matched filter, 29 ms) + core-model-error term (0.05 x flux x P_i)^2 on the covariance diagonal; broadening term off | 0.1690 | best. Bright 0.157 -> 0.144, least crowded 0.078 -> 0.071, crowded unchanged: the "few percent in the core" of real stars, weighted by flux, is the right way to stop trusting the core for bright stars. |

Tried locally, no gain: Laplacian/second-derivative shape freedom (helps single broad bright stars, hurts crowded), correlated-noise model (sharper weights hurt cluster 2), empirical covariance from the stamp, symmetric-min deblending, NNLS deconvolution, recentring with prior (gated: +0.0004), averaging/median of estimators, peak-selection bias correction, global rescaling. Floor: ~25% of the error is capped stamps where the peak finder sits on a brighter unresolved blob.
