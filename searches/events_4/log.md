# Log (s5)

Local replica of the judge: work/lj.py (own adapter + lib/core exam; reproduces official numbers exactly). Per-patch analysis: work/an.py. Drafts in work/dev/.

Key early finding (drafts cm1-cm3): every grid-voting objective (nearest/bilinear IWE + blur) locks in to integer-pixel velocities (u=0 / v=0) because real events sit on the pixel grid while pushed events do not; this, not the idea, ruins start programs' response. Exact sub-pixel Gaussian splats (sigma 1, 6x6 taps, energy shift-variance 2e-4) or exact Fourier phases remove it. Coarse search must also use exact positions (Fourier modes per time slice), otherwise it starts in the u=0/v=0 basin.

| file | idea | judged | learned |
|---|---|---|---|
| r01_cmax_exact_splat | CMax: coarse = space-time autocorrelation of exact-position Fourier modes (sigma 3), fine = Newton on time-sliced Gaussian-splat IWE variance (sigma 1) in Fourier, Gaussian event window r=11 in warped coords | 5.24 | 3x better than best start (17.0). Response ~1 (equivariant), remaining error = split (slow patches) and leak (uneven patches). Window sweep: r=8 6.26, 11 5.24, 14 5.82, hann20 6.17 (leak 1, split 8.9), flat32 7.95 (split 4.7, leak 15) -> need adaptive centre/surround. |

Drafts after r01 (local judge only):
- sigma sweep (flat32 window): sigma 0.7 best (7.63), 1.0 7.95, 1.4 8.99, 2.0 14.1 -> larger blur loses the tangential (aperture) information, Newton then stops on a flat ridge and the response in the weak direction breaks (M_yy 0.6-1.2). Raw-coordinate border taper did not help (response worse).
- Split dominates the error (r01: removing split -> 1.5, removing leak -> 4.5). Flat 32 window has the lowest split (4.7) but leak 15.
- cm5/cm7 "random-effects" centre-vs-ring combination with noise from 4 block groups (one-step half-sample estimates): leak 1-9 but split 10-15. Centre Newton started at the full estimate cannot follow when the ring is pushed (basin width ~30 px/s) -> leak stayed in fast patches; fixed by a separate coarse search for the centre (event weights from the full warp).
- cm7b (centre coarse + multistart, Cauchy gate lam = 1/(1+D^2/D0^2), D0 15): 5.33, kap (noise-aware D0) 5.22. Fast and medium patches excellent (3.1-3.5) and uneven 7.8, but slow patches 9.3 (split 20): the centre alone sometimes picks a wrong basin in one half -> capped 100 px/s patches (138, 171).
- Machine is heavily shared: r01 timing went from 35 to 89 ms judge-style; compare speed relative to r01 (work/tm.py).
| r02_centre_ring_gate | full CMax + separate centre (own coarse, halves-consistency) and ring, Cauchy gate D0=15 | 4.87 | leak 1.7 but split 8.3 from centre-basin flips in slow patches; D0 25 4.99, noise-aware D0 (kap 4) 4.77 locally, centre only 5.87 |
- cm12 (keep the full estimate as default centre unless every block half prefers another centre): 6.36, leak and response break (default follows the pushed ring). Dropped.
- cm13 (centre objective regularised by beta*ring): beta .05 4.95, .15 5.00, .25 5.23 - lower split but the regularised centre follows the ring push -> leak. Dropped.
- cm14 two-scale contrast (Fourier weights 1+mix*exp(-(s2^2-s1^2)k^2), s2=2) + noise-aware gate kap 4: mix .5 4.59, 1 4.58, 2 5.12, 4 5.43 (local). Smoother objective = fewer spurious centre maxima in sparse patches.
- speed: cm14 was ~2.8x r01; cm16 = same logic, groups computed in the full pass, in-place wrap fold, 4 time slices, coarse 12 slices/25 px/s grid.
| r03_gate_noise_twoscale | r02 + noise-aware gate (4 block groups) + two-scale contrast (sigma .8 + sigma 2 Fourier weights) | 4.61 | best so far; but 98 ms/call judged on a loaded machine (~1.7x r01 cpu) -> must get faster. 4 slices instead of 6: 5.46 (worse); 2 groups 4.77 at 1.17x r01 cpu; fmax 8000 4.72 |
- merged polarity in the fine stage: 5.79 (vs 4.61) -> keep polarities separate.
- coarse grid 40 px/s instead of 25: 4.58 (no loss, faster). 5 slices 4.66.
- cm19 evidence test (shrink D by the fraction of block halves where the centre prefers its own optimum over the full estimate): 4.89-5.30, leak rises. Dropped.
- cm20 centre noise from full Newton re-estimates on block halves: 5.18-5.49, leak rises (noise overestimated when the centre is far from the pilot). Dropped.
| r04_gate_sigma065 | r03 with sigma 0.65 (+sigma 2 mix), D0 11, coarse grid 40 | 4.43 | 53 ms; sigma 0.5 4.63 (split up), D0 20 4.69 |
| r05_gate_countprior | r04 + centre-noise prior from centre event count, sd = 15*(100/N_c)^2 | 4.15 | 62 ms. Split drops a lot (sparse centres no longer flip the gate), leak rises in slow/uneven. Linear prior (100/N_c) too strong (4.50-4.87); bagging the gate over block halves no gain (4.46); centre window c0 12.5 4.38, 7 5.33; kmax 3.1 4.49 |
- speed: rewritten splat indexing + coarse 2000 events (cm24): same score 4.16 locally, ~1.4x r01 cpu. Cheap first pass without groups (cm25): no gain.
- mix 0.5/2, sigma2 1.4 around r05: 4.22-4.26 (flat; r05 settings kept).
- lag weighting of the pair sum (pairs of time slices weighted 1 + 0.5*beta*(dt/(T/2))^2, done with time moments up to 4): beta +1/+4 4.82/4.87 (long baselines hurt slow patches), beta -0.25 4.14, -0.5 4.07, -0.65 4.05 -> short time lags are more reliable (edges are not perfectly rigid over 50 ms, delayed events). Testing general lag windows (lag-domain Newton, cm27).
| r06_gate_lagweight | r05 + short-lag emphasis (pair weight 1-0.325*(dt/(T/2))^2) | 4.05 | Gaussian lag window tw 30 ms 4.07, 20 ms 4.18, 13 ms 4.89. 103 ms judged on a busy machine |
- around r06: sigma .55 4.02, .75 4.53; kmax 2.3 4.18; 5 slices 4.24; ring taper start 16 4.08 / 26 4.04; polarity mixing (sum/difference channels weighted 1+-g) g=.3 4.05, -.3 4.21; density down-weighting of events (nearest-pixel counts) .5 4.03, 1.0 4.77 (rounding to pixels breaks the response again). Plateau ~4.05.
- remaining loss is concentrated: 4 patches with <170 centre events and large centre/surround difference (151,152,114,171) cost ~0.7 of the 4.05 through leak; sparse centres cannot be measured alone.
| r07_gate_fast | r06 restructured: ring without block groups and without its noise term (sr=0 locally 4.02), centre/ring splatted separately | 4.02 | ~1.35x r01 cpu (~47 ms unloaded); judged 65 ms on a loaded machine |
- cm32 affine (piecewise-translation affine CMax on a 3x3 / 4x4 cell partition, report w0 at the centre): 8.97 / 8.11 alone vs 8.63 full window -> more variance, not less; the dense-patch split (~1.3 px/s) is not from flow gradients. Dropped.
- burst down-weighting: an event that follows an event of the same polarity at the same place (<0.5 px in x and y, found with four half-pixel-shifted hash grids so that it also works for pushed, non-integer coordinates) within ftau gets weight fw. Rounded-pixel version: 4.10 (response breaks); tolerant version: fw .3/3 ms 3.84, fw .5/5 ms 3.76. 19% of events follow within 3 ms, 40% within 10 ms (delayed trailing events of one edge passage).
| r08_burst_weight | r07 + burst down-weighting (follower within 5 ms and <0.5 px, same polarity -> weight .3) | 3.73 | fast patches split 2.8 -> 1.9; fw .5/5ms 3.76, .5/10ms 3.87 (pushes move a burst by up to .7 px in 10 ms -> response breaks), .7/5ms 3.88 |
- burst weight by rank in the burst (fw^rank .4: 3.77; 1/(1+1.5 rank): 4.02) and coarse search with burst weights (3.74): no gain over flat .3.
- isolated-event down-weighting (no neighbour within ~2 px / 10 ms on shifted grids): 4.85-5.29, response breaks (whether an event is isolated changes under the push). Dropped.
| r09_burst_sigma055 | r08 with sigma .55 | 3.57 | sigma .48 3.71, kmax 3 3.59, 6x6 taps 3.57; beta -.4 3.75, D0 14 3.76 |
- burst weight 0 / .15: 3.61; 7 ms window 3.53 (pushes move a burst by up to .48 px in 7 ms, at the tolerance edge; kept 5 ms).
- event-count-adaptive kernel (count is unchanged by pushes): sigma *= max(1,(Nref/N)^g): Nref 1500 g .25 3.47; Nref 4000 3.79.
| r10_sparse_sigma | r09 + sigma*max(1,(800/N)^.25) | 3.46 | Nref 1000 g .5 3.47, Nref 1500 g .5 3.58 |
- count prior strength after burst weighting: ns 5 3.46, 7 3.49, 10 3.44, 15 3.46 (r10), 22 3.61; kap 2 3.44 (flat).
| r11_more_events | r10 with fmax 20000 and ns 10 | 3.37 | fmax 12000->20000 alone 3.39 (response .6->.3: the subsample changes when the crop changes under a push), no cap 3.38; 8 slices 3.63 |
- burst detection ignoring polarity 3.42; 7 ms 3.36 (noise level).
- cm39 limiting how far the centre may move from the full estimate (50/80 px/s): 4.99/4.76, breaks response and leak in fast patches. Dropped.
| r12_sparse_mix | r11 + sigma-2 share raised for sparse patches, mix = max(1,800/N) | 3.30 | mgam .5 3.34, 2 3.30; with Nref 2000 3.56 |
- around r12: beta -.5 3.30, -.71 3.30, sigma .5 3.46 (plateau).
- centre window c0 12: 3.74, c0 8: 3.43, 9/14: 3.64 (10/16 kept).
- ablations of r12 (local = judge): without burst weighting 3.67, without lag weighting 3.65, without the centre/ring gate (full window only) 8.33 (split 3.4 but leak 17.6).
| r13_gauss_gate | r12 with a Gaussian gate exp(-D^2/2(D0^2+noise)) instead of Cauchy | 3.17 | factor .5 3.48, .7 3.29, 2 3.39; D0 9 3.17; re-splat threshold 3 px/s 3.28 (Cauchy) |
- around r13: ns 6 3.37, 15 3.33, kap 8 3.37 (r13 settings kept).
- alt-centre acceptance with 5 of 6 halves 3.31; never accepted 3.27 (alt contributes little).
| r14_ablate_no_burst | r13 without burst down-weighting | 3.63 | burst weighting worth 0.46 |
| r15_ablate_no_gate | r13 full window only | 8.33 | gate worth 5.2 (leak 17.6 without it) |
| r16_ablate_no_lagweight | r13 without lag weighting | 3.48 | lag weighting worth 0.31 |

Final: r13_gauss_gate 3.17 (47.7 ms judged), r12_sparse_mix 3.30, r11_more_events 3.37. 16 of 24 judge runs used; the local replica (work/lj.py) reproduces the judge exactly, so most screening was done locally.
