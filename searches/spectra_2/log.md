# Log (s6, radial velocity)

Own check: work/check.py (own pushes toward/away from rest, own random halves with 40-90 px blocks, different seeds). Start methods on it: h1 43, h6 42, h4 45.

- r01_sincfit: divide by T, fit B = P(x)A(x-v) with exact Fourier shift (no pixel locking), cubic P, noise weights from both nights. Not judged. Check 24 (rawresp 10 m/s but split outliers: GN wanders, wrong CCF peaks).
- r02_sincfit_robust: + envelope norm, strong telluric down-weight, trust region, early robust weights. Not judged; check worse (robust weights before convergence kill the lines).
- r03_sincfit_grid: start from chi^2 grid around 3 CCF peaks, GN to convergence, then robust. Not judged; check 21.
- r04_sincfit_ncc: coarse start = masked normalised CCF (correct overlap/masks per lag). Not judged; check 20.2 (fixes telluric half failures).
- r05_lowpass_robust: + Gaussian 0.8 px low-pass of both spectra (noise x noise beating made double minima for weak-line halves) -> check 15; telluric pixels only mildly down-weighted in the fine fit (KT .1) but strongly in the coarse search, 3 robust passes at 3 MAD -> check 14.7. JUDGED 20.09 (h1 51). Split dominates (star1 60, tel 112); response tiny except tel/fast.
- (tmp variants, not judged) log-flux band-pass model: worse (tel 76). Gaussian low-pass width 0.65-1.0 all equal; Wiener filter no better. No continuum normalisation in the fine fit (raw/median with cubic P): check 18.1 (tmp_c_n0). Random-effects block combination (cap per-line weight): worse (22-25). Additive offset / width terms: worse. Variance floor: no effect.
- Diagnosis: split dominates (~90% of J^2). Star 3 is at the photon limit (synthetic-truth test matches). Star 1/2 halves disagree more than noise: e.g. window 61, the deep line and the weak lines give velocities 250 m/s apart (consistent across splits) -> real data inconsistency, not fixable by weighting.
- r08_telfit: tmp_c_n0 + fitted strength of atmosphere lines per night (3 position groups, columns s*L_k(x) and s*L_k(x-v) in the linear fit). Check 17.67 (tel 37->31). JUDGED 19.07 (tel 59->44), but 32.9 ms per call: too slow.
- r09_fast_edgetaper: r08 sped up (vectorised chi^2 grid, 5 pts/peak) + 16 px taper at the B-frame window edges (lines leaving the window fade out; window 145 push error 22->11 m/s). Check 17.47. JUDGED 18.89 (22 ms). Worst: 131, 33, 170, 61, 154.
- r10_noemission: r09 + zero weight (own frame, dilated 7 px) where a night rises >3 sigma above its continuum inside atmosphere lines (atmosphere line weaker than T: false emission bump after dividing) or >8 sigma anywhere (spikes). Fixed window 33 halves. Check 17.12. JUDGED 17.52 (tel group 40.6->24.0).
- r11_symmetric: r10 run both ways (B vs shifted A, and A vs shifted B from -v), answers averaged; removed duplicate continuum filters; 2 robust passes. Check 16.49. JUDGED 16.55 (23 ms). Synthetic-truth errors equal the photon limit (CRLB) for all stars -> remaining judged error is noise plus real inconsistencies; info-poor halves (e.g. 131) are hopeless.
- r12_xspec (different family, not judged): cross-spectrum phase slope with Wiener weights after r10 preprocessing. Synthetic star1 27 m/s vs 6, check 40.5: the overlap windowing loses to the LS template fit; dropped.
- r13_floor: r11 + variance floor 0.6 (deep cores weigh less). Check 16.42, JUDGED 16.52 (= r11 within noise).
- r14_softrobust: r11 with robust cut 6 MAD. Check 16.27, JUDGED 16.30. Ensemble of 3 filter/degree variants: no gain (errors fully correlated).
- r15_ripple: residual periodogram shows a ripple of period 60-80 px in the ratio of the nights (strong in star 1/2, fringing-like); r14 + up to two ripple frequencies (cos, sin, x drift) added to the continuum ratio. Check 15.54 (r14 16.27), DEG 30 polynomial instead: worse. JUDGED 16.08 but 36.7 ms per call: too slow.
- r16_ripple_fast: r15 sped up (reverse direction reuses prepared spectra; joint GN step). Check 15.76. JUDGED 16.21 (16.7 ms).
- (tmp) width term (beta*A'') in r16: check 15.94 vs 15.76, no gain.
- r17_telvar: r16 with atmosphere handled by variance term 0.03*depth instead of weight curve. Check 15.71; JUDGED 16.39 (no gain).
- r18_lowpass1: r16 with low-pass 1.0 px. Check (3 seed sets) = r16. JUDGED 15.99 (best so far, within noise of r15/r16).
- r19_oneway (ablation): r18 one direction only: JUDGED 16.02 (symmetric average no longer matters once ripple is modelled). r20_noemask (ablation): r18 without false-emission/spike masks: JUDGED 17.67 (tel 41) -> masks worth ~1.7.
- (tmp) ripple band widened to 30-300 px with 3 frequencies: worse on two seed sets.

Summary: best judged r18_lowpass1 15.99, r19_oneway 16.02, r15_ripple 16.08 (too slow, 36.7 ms), r16_ripple_fast 16.21 (start: h1 51.0). 15 of 24 judge runs used; the rest held back because the last variants moved the judged value only by noise-level amounts (+-0.2) and the synthetic-truth test shows the estimator is at the photon limit.
