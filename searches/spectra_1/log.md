# Log (judged error in m/s; baselines: h1_ccf 51.0, h6 52.0, h4 59.8)
- local proxy evaluator work/localeval.py (own response/split imitation) used to screen ideas before judging.
- r01_symfit: symmetric template fit (both spectra spline-shifted by v/2), Chebyshev continuum, tellurics divided+masked, hard 4-sigma clip. **69.3**. Response bad (141 on star 3, 166 >30 km/s): interpolating B and hard masks/clips make the answer jump when the star moves.
- r02_logfourier: log-flux fit lb(x)=la(x-v)+poly, A shifted by exact Fourier shift, B never interpolated, smooth cosine edge tapers in both frames, smooth telluric down-weighting, Cauchy weights, high-pass log CCF start. **30.85**. Response now 9-19; split dominates (atmosphere windows 191, few lines 125).
- r03_telfit (not judged): r02 + fitted depth scale of atmospheric lines per night (logT terms) and milder telluric down-weighting. Proxy: small gain on atmosphere windows.
- r04_multistart (not judged): r03 + up to 4 cross-correlation peaks refined, lowest weighted misfit wins. Proxy: removed a catastrophic wrong peak in a split half (window 49, periodic atmospheric band).
- r05_wiener: r04 + both log spectra low-passed by the same adaptive Wiener filter (noise power from f>0.35 c/px) before the fit. **19.05**. Big gain in both parts (template noise at high frequency was feeding the derivative). Worst left: 131 (very few lines), 170, 33, 74, 61.
- r06_linerobust (not judged): r05 + per-line-segment velocity offsets, soft down-weighting of disagreeing segments. Proxy worse (split 34.7 -> 37.3): line-level clipping adds noise. Dropped. Proxy tuning of degree/ramp/telluric width/Cauchy scale moved nothing (<3%).
- r07_tuned: r05 with edge ramps 24 px and milder telluric weighting (TW .15). **20.52** - worse: atmosphere windows split 77->127 (window 49 back to 400). Mild telluric weighting hurts split; response improved a bit.
- r08_telstrong: r05 with stronger telluric weighting (TW .03). **18.42**: atmosphere windows 44->36 (split better, response worse 19->25).
- r09_telvar: telluric handled as added variance (0.1*(1-T))^2 per frame on top of an absolute photon-noise variance measured from the high-frequency power (so masking adapts to S/N). **18.29**: atmosphere 34.8, response there 16. Judge's split seems to use the reference V to place lines, so windows where V is off (33, 49) look bad whatever we do.
- r10_amargin: r09 with a fixed 64 px margin in the first spectrum's frame (same lines used whatever the motion). **19.36**: response without atmosphere 2.8->1.8, but fast windows unchanged and split worse (less data). Dropped.
- r11_optfilter (not judged): filter sqrt(2S/(2S+N)) (shift-optimal for two noisy copies) instead of Wiener. Monte-Carlo noise test: no gain. Noise injection shows r09 already sits near the Cramer-Rao level; a stretch term (velocity gradient) and stationary-feature (missed telluric) pattern were checked in the residuals: not significant. Split errors of few-line windows look like plain line noise.
- r12_kappa2: r09 with telluric variance coefficient 0.2. **18.37** (no change; atmosphere response worse, split same).
- r13_ramp72: r09 with 72 px tapers. **18.48** (fast-window response 9.5->9.3 only; star 3 split worse).
- r14_cauchy5: r09 with Cauchy scale 5 instead of 3. **17.62**: split better in stars 2/3 and fast windows (clipping was throwing away good line pixels), but star-1 atmosphere response worse (9.3).
- r15_cauchy8k2: Cauchy 8 + telluric variance 0.2. **17.24**: stars 2/3 better again, but atmosphere response 38.
- r16_nocauchy: no outlier weights. **18.15**: atmosphere response 60. => outlier rejection is only useful near atmospheric lines; elsewhere it costs precision.
- r17_cauchytarget: Cauchy 3 only within 6 px of atmospheric lines (either frame), 8 elsewhere; telluric variance 0.2. **17.10**. Atmosphere response back to 19, but atmosphere split 64 (r09: 53): windows with many atmospheric lines also carry missed weak ones away from the known lines.
- r18_cauchywin: r17 but strict Cauchy everywhere when >2% of pixels are atmospheric. **16.90** (atmosphere 35.3, stars 2/3 keep the r15 gains).
- r19_twoway (not judged): r18 run in both directions and averaged. Monte-Carlo noise and proxy unchanged, double cost. Dropped.
- r20_deg10: r18 with Chebyshev degree 10 continuum (residuals showed some excess low-frequency power in star 1). **17.33** - worse. Keep degree 4.
- r21_betaprior: r18 + Gaussian prior (0.3) on telluric depth scales. **16.92** (no change).
- r22_deg2: r18 with continuum degree 2. **17.17**: star 3 better (14.2), star 1 worse (window 76). Degree matters per window.
- r23_bicdeg: r18 with continuum degree 2 or 4 blended by a smooth BIC weight. **16.91** (no change; the r22 star-3 gain did not come from the continuum).

## Summary
Best: r18_cauchywin 16.90 (r23_bicdeg 16.91, r21_betaprior 16.92); start methods 51-110.
What helped: (1) log-flux template fit with exact Fourier shift of the first spectrum, B never interpolated, smooth edge tapers (69 -> 31, mostly response);
(2) same adaptive Wiener low-pass on both spectra (31 -> 19); (3) atmospheric lines as extra variance plus fitted depth scales (-> 18.3);
(4) outlier down-weighting only where atmospheric lines are (soft elsewhere) (-> 16.9).
What did not: line-level clipping, wider/narrower tapers, fixed margins, higher/lower continuum degree, two-way averaging, shift-optimal filter, priors.
Remaining error is mostly split in few-line windows, which looks like genuine line-to-line scatter (noise injection shows the fit is at the Cramer-Rao level).
