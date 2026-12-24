# log (p2)

- r01_bgsub_s1: s1 pipeline on A-G (background removed, then top-hat). 0.2668 (s1 0.3170). Removing G is the single big win: split halves to ~1/2 in every group; static pattern no longer pulls toward zero. Jet exit still 0.32-0.37, driven by a few shear-layer windows (centre on the interface) where affine LK converges to a 0/7 px compromise that flips under push.
- r02_bgclip_s1: A-G clipped at 0, no top-hat. 0.2680. Same as r01; clip vs top-hat doesn't matter.
- r03/r04 (not judged): layered motion, candidates from a wide (sigma 22) correlation, soft per-pixel labels. Probe: huge leak (the centre's own peak drowns in the wide correlation when surroundings are pushed).
- r05_layers_union: r04 + narrow candidates. 0.5588. Bad: soft labels on empty pixels and per-layer affine LK make everything unstable (split 0.75-0.94 in jet exit).
- r06_dense_cand_lk: dense per-pixel translational LK per candidate + soft per-pixel candidate choice, mean over centre. 0.4434. Per-pixel decisions are too noisy (split 0.6) and drift at layer interfaces; even dense turbulent flow is worse than one affine fit (0.16 vs 0.12). Dropped the per-pixel line (r08 clamp variant not judged).
- r07_bgsub_narrow: r01 with narrower supports (corr sigma 6.5, cost 7, wide LK 6.5). 0.2649. Small gain: leak down a bit, split about equal.
- r10_narrow_prefilt: r07 + Gaussian 0.8 prefilter. 0.3026. Ways become equal and response improves (lens 0.57->0.37), but split doubles: blurring throws away the information the half-particle exam needs.
- r09_bgsub_softsel: r01 with Boltzmann mix of converged candidates (T=0.006) instead of argmin. 0.2621. Small gain; continuity helps.
- probe on unsteady jet: its response 0.25 is one ambiguous window (F001 #3), not a systematic bias.
- r11_soft_narrow: r09 + r07 narrow supports. 0.2634. Ways 2/3 better (0.245/0.233) but way 1 (FFT-shift push) stays 0.263: the worst way is the bottleneck.
- r12_softer_morecand: r11 + T=0.015, 4 candidates above 0.3 max. 0.2721, 115 ms. More candidates add wrong modes; too slow.
- r13_soft_narrow_pf05: r11 + light prefilter sigma 0.5. 0.2574. Light blur balances the three ways (0.257/0.253/0.251) with only a small split cost (r10's 0.8 was too much).
- r14_soft_pf05: r09 (wider supports) + prefilter 0.5. 0.2549. Best so far; with the prefilter the wider supports win again.
- r15_pf035: r14 with prefilter 0.35. 0.2601. Too little blur: way 1 again the worst (0.260 vs 0.245).
- r16_pf05_softer: r14 with candidate mix T=0.012. 0.2546. Best, essentially equal to r14.
- r17_pf062: r14 with prefilter 0.62. 0.2679. Ways equal but split rises; 0.5 is the sweet spot.
Summary: G removal (0.317->0.267) and a light 0.5 prefilter that equalises the three push methods (->0.255) did most; soft candidate mixing gave ~0.005. Per-pixel/layered models failed (noise). Remaining error: a few shear-interface windows in the jet exit where the affine fit flips between modes.
