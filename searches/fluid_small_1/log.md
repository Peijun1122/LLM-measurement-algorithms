# Log (r-programs)

Local proxy (my own, scratch only): push B-F by fractions of the window speed with the camera pattern F kept fixed, surroundings-only push, particle-half masks. It reproduces the judge's jet-exit response failure only when F stays fixed, so the judge keeps the camera pattern still.

- r01_affine_lk_baseline: copy of c1_affine_lucas_kanade for the breakdown. Judged 0.2489. Jet-exit groups dominate (response 0.5-0.6, split 0.3-0.5, leak 0.25-0.38).
- r02_tophat_affine_lk: grey-opening top-hat background removal before the affine LK. Judged 0.2167. Response in unsteady jet 0.17 -> 0.04 (static background was pulling it), exit response 0.50 -> 0.44; turbulent split worse (0.12 -> 0.20).
- r04_boxcorr_lk (proxy only): central 24x24 box correlation init. Split much worse (fewer particles -> peak flips in half images). Not judged.
- r05_dualplane_lk: sum of box + Gaussian correlation planes for the init, LK with sigma 6.5. Judged 0.2449: split worse in all groups, response not better. Small support costs more in split than it gains.
- r06_adaptive_support_lk (proxy only): wide/narrow LK blended by agreement within noise. Split worse, leak barely better; not judged.
- r07_soft_modes_lk (proxy only): soft mixture of refined correlation modes scored by local NCC. Spurious affine modes score well; unstable. Not judged.
- Diagnosis: exit response error = about 5% windows that flip between motion modes when B is pushed by a fractional amount (the interpolation blurs B and changes peak heights). Smoothing both images (sigma 1) for init and final LK stage removes most flips.
- r08_smooth_reg_affine_lk: final LK stage and init on sigma-1 smoothed images + weak affine-gradient regularisation. Judged 0.2560: exit response slightly better (0.43/0.42/0.34) but unsteady and turbulent much worse (smoothing and regularisation bias vortical flow, leak up). Blur-proofing by smoothing everything is too costly.
- r09_tophat_asinh_affine_lk: asinh compression scaled by the noise level. Judged 0.2457: best splits so far in unsteady/turbulent (0.08/0.10), but exit-few much worse (0.45): compression lifts the faint camera pattern and faint resting particles.
- r10_tophat_softclip_affine_lk: compress only the brightest particles (scale 0.25 x p99). Judged 0.2353: dense groups keep the gain, exit still worse than r02.
- r11_multistart_lk: r10 preprocessing, affine LK from the three strongest correlation peaks, keep the lowest robust Cauchy cost. Judged 0.2235: exit leak drops a lot (0.18 -> 0.09 many, 0.26 -> 0.15 lens).
- r12_multistart_lk_linear: r11 without compression (r02 preprocessing). Judged 0.2112, new best. Compression helps dense flows but hurts the jet exit; global-cost mode choice helps exit.
- r13_multistart_smoothcost: five starts, threshold 0.3, cost on sigma-1 smoothed images. Judged 0.2108 (tie): exit-few response better, unsteady response worse (0.04 -> 0.14, spurious extra starts win in vortices).
- r14_soft_multistart: three starts, Boltzmann blend of modes by smoothed cost (T=0.004). Judged 0.2110 (tie). The blend neither helps nor hurts: hard windows have all modes nearly equally bad.
- r15_multistart_narrow: r12 with final LK sigma 5.5 (was 7). Judged 0.2092, best. Narrower support lowers turbulent split (gradient heterogeneity between particle halves) and leak; unsteady slightly worse.
- r16_localnorm_multistart (proxy only): local contrast normalisation + search range 11. Proxy no better; the leak windows (centre next to a lit wall) were unchanged. Not judged.
- r17_box_multistart (proxy only): flat 24x24 box weights. Split much worse (corners exposed to curvature). Not judged.
- Diagnostic: with the camera pattern removed entirely (proxy cheat), exit response hardly changes; with integer pushes it drops only a little. Remaining flips come from genuinely bimodal shear windows (jet 7 px next to fluid at rest).
- r18_linearcorr_multistart (proxy only): zero-padded linear correlation for the starts. Mixed; not judged.
- r19_layer_blend: soft per-pixel layer ownership, area-weighted blend of modes. Judged 0.3931, far worse everywhere: spurious modes always receive some weight. Hard choice of the best mode is better than any blend.
- r20_quadratic_final (proxy only): quadratic final LK stage. Leak better, split worse, twice as slow. Not judged.
- r21_multistart_mildclip: r15 + asinh compression of only the very brightest (scale 0.5 x p99). Judged 0.2110: unsteady, turbulent and lens better (leak and split drop), exit-few worse (0.31 -> 0.35, response up). Same pattern as r09/r10: compression helps dense images and hurts sparse ones.
- r22_twoscale_cost: r15, mode chosen by robust cost summed over sigma 5.5 and sigma 9 neighbourhoods. Judged 0.2082, best by a hair (exit-few 0.306).
- r23_adaptive_support: r22 + wider final LK (sigma 7.5) blended in when it agrees with the narrow one (scale 0.2 px). Judged 0.2059: unsteady 0.093 -> 0.083; in practice almost always wide because disagreements are mostly < 0.1 px.
- r24_adaptive_support_tight: agreement scale 0.05 px, so the choice really adapts per window. Judged 0.2052, best.
- r25_hotpixel_adaptive (not judged): one-pixel spikes common to both frames turned out to be mostly particles at rest, not camera hot pixels; dropped.
- r26_adaptive_mildclip: r24 + mild compression. Judged 0.2076: again better unsteady/turbulent/lens, worse exit-few (0.30 -> 0.34).
- r27_adaptive_clip_support: compression faded out when many isolated particles stand on a dark background. Judged 0.2106: lost the dense-image gain, exit-few still not back. Exit-few moves by about +-0.02 between near-identical programs (flip-dominated), so small differences there are noise.
- r28_linear_choice_clipped_refine: mode chosen on linear images, only the final refinement on compressed images. Judged 0.2184, worse: compression hurts the exit even in refinement alone.
- r29_adaptive_wider: r24 with the wide support at sigma 9. Judged 0.2056, same as r24 (the wide stage rarely wins at 0.05 px).
- r30_ensemble_linear_clip: average of the r24 pipeline on linear images and on softly compressed images. Judged 0.2045, best (21 ms per call). Takes part of the compression gain in unsteady/lens, part of the loss in exit-few.

Summary: 21 judge evaluations used. Best r30 0.2045, r24 0.2052, r29 0.2056 (start best 0.249).
What helped: top-hat removal of the static background (0.249 -> 0.217); several starts with the lowest robust matching cost (exit leak and flips, -> 0.211); narrower final support sigma 5.5 with a wide support only where it agrees (-> 0.205).
What did not: smoothing for blur-proofing, box-shaped or box-correlation supports, local contrast normalisation, soft blends of motion modes (0.39), quadratic model, hot-pixel removal; intensity compression helps dense flows but always hurts sparse jet-exit windows.
Remaining error is dominated by about 5% of jet-exit windows where a 7 px jet and fluid at rest compete at the centre; the choice flips when the second image is pushed or halved.
