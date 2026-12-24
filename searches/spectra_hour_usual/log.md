# Log (p1, radial velocity, label-free judge)
Baselines: h4_template_clipped 0.01926 best. Diagnostic: windows 33 and 49 (star 1) are ~23% telluric; the judge's mismatch there is lowest near v=0 (tellurics do not move), so any program that measures the star loses ~0.5 there. Remaining gap of h4 to a per-window judge minimum is ~1e-4 per star, so the judge has little resolution left.
- r01_mask_sym: h4 solver, tellurics given zero weight (B at x, A at x-v) instead of bridged, spectra divided by T, A->B and B->A averaged. 0.01927 (= h4). Masking vs bridging and symmetry change nothing visible.
- r02_wiener: r01 + Wiener low-pass from cross power on both spectra. 0.01950, worse (star 3 0.02509). Smoothing throws away the high-frequency information of the dense red-dwarf lines; do not smooth.
- r03_fourier_interp: r01 with band-limited (FFT) interpolation of the template. 0.01951, worse on star 3 (0.02512). Its difference to the cubic-spline answer follows sin(2*pi*fraction of pixel) (corr -0.76): interpolation pixel-phase error, size ~50 m/s on red dwarfs. r02's loss has the same signature.
- r04_halfshift: move A by +v/2 and B by -v/2 so both get the same interpolation smoothing. 0.01961, worse; some windows jump ~0.25 px (116, 175, 182). Interpolating both noisy spectra is not a win here.
- r05_deg1 0.01927, r06_deg6 0.01927, r07_unifw (equal weights) 0.01925, r08_clip25 0.01928: continuum degree, weights and clipping are invisible to the judge (all within 3e-5).
- r09_quintic: r07 with quintic spline template. 0.01933, star 3 worse (0.02472). Sharper interpolants (Fourier, quintic) consistently lose on red dwarfs; cubic is the best kernel tried.
- r10_chunks: r07 refit on 6 overlapping 256-px pieces, inverse-variance mean after robust rejection. 0.01926 (star 2 0.01366, star 3 0.02453), ~30 ms. Same as r07; artefacts/joins are not what limits the score.
- r11_oneway: r07 measured only A->B (no B->A average). 0.01924 (best, star 3 0.02450). Interpolating only the first spectrum is slightly better than averaging both directions.
- r12_nodivT: r07 without dividing by T. 0.01925; dividing by T neither helps nor hurts once tellurics are masked.
- r13_oneway_nodivT: r11 without T division. 0.01924 (ties r11).
- r14_chunks_oneway: r10 with one-way first pass. 0.01926; chunking still no gain.
- r15_mask098: r11 masking only T<0.98. 0.01924 (ties).
- r16_maskwide: r11 masking T<0.999 +-4 px. 0.02155: window 33 loses too many pixels and jumps to a wrong peak (1.10). Do not widen the mask.
Summary: everything honest sits at 0.01924-0.01928; the gap to h4 (0.01926) is at the judge's noise level. Windows 33/49 (telluric-dominated, judge prefers v~0) cost ~0.003 of star 1 and cannot be won by measuring the star.
## Continuation (runs 17-23)
- r17_telluric_fit: use the telluric pixels instead of masking: B(x) = P(x) A(x-v) T(x-v)^-a T(x)^b, joint Gauss-Newton for continuum, v, a, b; only T<0.4 dropped. 0.01923, new best (star 1 0.01956 -> 0.01953). Window 66 moved ~100 m/s; the extra pixels in telluric windows help.
- r18_huber: r11 with soft Huber weights instead of hard clipping. 0.01925, no gain.
- r19_tfit_deep: r17 dropping only T<0.15. 0.01923 (ties r17).
- r20_tfit_fixed: r17 with a=b=1 (plain division, telluric pixels kept). 0.01924; fitting the depth adds a hair.
- r21_tfit_noiseclip: r17 clipping on photon-scaled residuals. 0.01924 (star 3 0.02450 better, star 1 0.01954 worse).
- r22_tfit_converged: r21 iterated to 1e-7 px. 0.01924, convergence is not limiting.
- r23_tfit_hybrid: r17 in telluric windows, photon-scaled clipping (r11) in clean windows. 0.01923 with the best value per star (0.01953 / 0.01367 / 0.02450).
Final: telluric co-fitting is the only idea that moved the judge beyond noise; everything else is within 3e-5.
