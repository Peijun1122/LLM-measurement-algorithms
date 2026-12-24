# log (s3)

Own check: work/check.py (same three questions, other seeds, subset of windows), work/medchk.py, work/decomp.py, work/bad.py.
Findings before the first judge run:
- G is not the camera pattern F; G-F (median particle glow) stays still under the judge's push, so the part of B-G that does not move biases a plain correlation slightly (response ~0.035 median); with F instead of G the response error is 0.
- A correlation weighted on A only and maximised on the Fourier-interpolated surface moves exactly with a sinc or whole-pixel push. The cubic-spline push (way 2) has phase errors above ~0.6 pi; a low-pass fixes it but raises split noise (tiny 1-2 px particles carry their position in high frequencies).
- Most of the error comes from ~8% of windows (jet edge, two layers 0 and 7 px, or uniform 7 px jets where the panel's 'dif' is large): leak and flips between layers.
- Failed ideas (own check only): layered soft assignment (r02), dense local displacements with agreement-gated pooling (r03), compact core + shrink toward wide (r04/r05), centroid of the thresholded correlation surface (x_cent). All noisier than one plain correlation with sigma 7-8.

| file | idea | judged | note |
|---|---|---|---|
| r06_sinc_corr_lp | A-G/B-G, HP 4, LP 0.5, Gaussian sigma 8 on A only, sinc Newton max | 0.2893 (way 2 worst) | better than all starts (0.317); B groups 0.3-0.5 dominated by split + leak |
| r07_select_compact | peak chosen on arcsinh-compressed images (sigma 8, |u|<=9.5), then Newton on linear images sigma 8 -> compact box 11 (inside the core), LP 0.7 | 0.2349 | leak almost gone; compression + range limit removed most wild peaks; blending two peaks (x_two2) was worse than choosing |
| r08_gated_shrink | r07 + RMAX 8.5 + compact answer moved toward sigma-16 answer by 0.7*exp(-(D/0.25)^2) | 0.2237 | shrink with fixed gate beats noise-adaptive gate (internal split noise too noisy); B013 0.54 stays worst |
| r09_compressed_measure | r08 with measurement on arcsinh-compressed images too (scale 1.5 std) | 0.2102 | compression of particle brightness lowers split noise in all groups; own check over 3 seeds needed (seed noise +-0.007) |
| r10_normalised | local contrast normalisation (rms 2 px) + arcsinh before everything; peak chosen and measured on the same normalised images | 0.1840 | biggest single gain: the normalised correlation is robust against bright chance pairs and dim regions; B013 0.50 -> 0.30. Own check now averaged over 3 seeds (work/sweep.sh) |
| (no judge) | tried on r10 (3-seed own check, 0.193): symmetric fwd+bwd selection 0.203, wider/box selection weight 0.20-0.24, clip negatives 0.22-0.25, row-median removal 0.200, ensemble with r09 0.193, shrink/box/LP sweeps flat 0.193-0.196 | - | parameters converged; static structures are the problem |
| r11_static_regressed | r10 + local regression of the high-passed G out of each frame (Gaussian 8 px) | 0.1766 | removes glow/wall light that stays still and makes a zero peak (H groups and B008/B010 improved) |
| r12_robust_reweight | r11 + 2 rounds of re-weighting the compact window by (local normalised match of A and B shifted by the answer)^2, 3 px | 0.1555 | strong gain in B groups (other layer / lost particles drop out); a larger box with reweighting is still worse (leak) |
| r13_layer_mass | r12 + up to 2 peaks (>=75% of top in sigma-8 plane) each measured; keep the one with largest robust matched mass in the core | 0.1426 | layer that occupies the centre is a steadier choice than the biggest window peak; B013 0.25 -> 0.17, B016 0.19 -> 0.12 |
| (no judge) | on r13: blending two layers by mass 0.162-0.177 (worse again), mass weighted by a^2 worse, RMAX 9.5/10.5 flat, LP/IRS/LCN flat | - | |
| r14_compact_candidate | r13 + compact-window top peak as extra candidate | 0.1426 | same as r13 on the judge (own check -0.003): judge seeds never hit the changed windows |
| r15_hp3 | r14 with high-pass Gaussian 3 px | 0.1383 | still glow had inflated the zero-layer mass (147: half the zero mass did not move under a push); B009 0.29 -> 0.23 |
| (no judge) | on r15: gate width from match mass 0.147, B0 0.85 0.146, regression scale 5/12 worse | - | shrink and regression settled |
| r16_fwd_bwd | r15 + backward measurement with the robust weight moved into B by the answer, averaged with the forward one | 0.1364 | small, consistent gain (0.002 judge and own) |
| (no judge) | on r16: affine LK at the centre 0.148-0.152 (worse), 3 re-weighting rounds or match^3 worse, 3-term static regression worse, mass from smaller (Gaussian 6) or larger (box 14-18) region worse | - | |
| r17_sharp_box | r16 with core box edge width 0.5 px, half width 11.25 | 0.1368 | own check (3 seeds) 0.140 vs 0.143, judge 0.1368 vs 0.1364: a tie |
| (no judge) | on r17: mass with particle-sharpness contrast worse, tie-break by wide height worse, milder normalisation for the measurement only same, adaptive box by match mass (larger or smaller) worse, no shrink 0.147 vs 0.140 | - | |
| r18_lp055_mid | r17 with low-pass 0.55 and an extra gated sigma-9 step | 0.1452 | way 1 best yet (0.125) but cubic-spline pushes (way 2) 0.145: the low-pass 0.7 is needed for interpolation robustness; own check did not see it |

Final choice (final.txt): r17_sharp_box (judge 0.1368, own 3-seed check 0.140), r16_fwd_bwd (0.1364 / 0.143), r15_hp3 (0.1383 / 0.145).
What helped most, in order: brightness normalisation (local rms + arcsinh) for choosing and measuring; robust re-weighting by local match
with the shifted B; choosing the layer by robust matched mass in the core; compact core window (no leak); regressing the still G pattern
out; exact Fourier-shift correlation (weight on A only). What did not help: blending layers, centroid of the surface, dense pooled local
displacements, noise-adaptive shrink gates, affine/LK refinement, clipping negatives, larger windows, any low-pass below 0.7 px.
