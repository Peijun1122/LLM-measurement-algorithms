# Log (judged value = judge_tool.py; QUICK = my own check.py: own pushes, own split, leak with a fixed own centre/surround difference)

Start: s4 (Gaussian window CM, 100 ms compressed) judged 3.69, QUICK 4.02 -> my check tracks the judge roughly.
Lab notes before r01: Gaussian windows leak through their tails when the centre is sparse (L ~ 1 on such patches); Newton with 2 steps does not converge (window answer depends on the start = leak). Compact windows + convergence -> L ~ 0 for the 15 px window. Multi-start global search per window: split and response jump (unstable mode choice).

- r01_native_chain: native 128 px / 200 ms CM, slice cross-correlation start, compact windows 40 -> 26 -> 15 px by continuation, answer = 15 px window. JUDGED 3.40 (QUICK 4.41). Slow and mid patches fine (2.5); fast (8.6) and uneven (19.5) lose through response and leak = jumps between basins.
- r02_select_mid: candidates = local maxima of slice cross-correlation (2 centre weightings), each refined in a 26 px window, sharpest (self-energy removed) wins; 26 and 15 px windows with shorter time for fast motion (20 px travel), soft Lepski. JUDGED 3.63. Rec 16/18 1.4/1.5 (much better than r01), rec 20 8.0: patch 111 (empty centre, aperture, judge dif 124 px/s) alone sits at the 100 px/s cap = 0.83 of the total; 103 (fast, changing) next.
- Rebuilt my check (3 realizations, judge-like pushes towards rest + turn, half pushes, leak with the file's dif). One realization of the judge is very noisy on ~5 patches (a basin flip costs up to 100/120 = 0.8).
- r03_capped_cands: r02 + candidate Newton may move <= 30 px/s from its start (Newton at sigma 4 ran from one basin into another: patch 87, 117). QUICK 2.79 (r02 3.45, r01 4.30) but JUDGED 3.65: same 2 patches (111, 103) dominate the judged value.
- (lab) time window shorter for fast motion: D = 12 or 8 px travel makes response worse (T depends on |v|); D = 20 kept. A 40 px window added to the Lepski chain: no gain, response trouble. Candidate refinement on 5000 events (speed) made the basin choice flip under pushes (patch 116): back to 12000.
- r04_chain20: r03 with window chain 26 -> 20 -> 15 px (the 20 px step lets the 15 px window settle in its own optimum), soft Lepski over the three, 12000-event candidate refinement, looser tolerance. QUICK 2.37. JUDGED 3.32 (best so far). Slow 2.3 (patch 111 no longer capped), fast 9.7 (103 still lost), rec 16/18 1.6/1.6.
- (lab) plane-fit normal flow (local space-time planes, g.v = 1, robust LS): biased (speed x1.5, noisy gradients) and far noisier than CM; not judged. Last window ('s',10,16) or ('s',8,15) instead of ('s',6,15): QUICK 2.78-2.80 (worse, more leak).
- r05_chain20_ctf: r04 but every chain window refined coarse-to-fine (sigma 1 then 0.7); r04's sigma-0.7-only start kept the 15 px window near the 26 px answer (leak on 9, 111). QUICK ~2.37. JUDGED 3.06 (best). Slow 1.7, fast 9.6 (103), rec 16/18 1.6/1.5.
- (lab) Lepski parameters (kappa 3, cscale 2.5/5), a 12 px fourth window, per-event support reweighting (rw: weights from the blurred warped image) all worse in QUICK (2.5-3.6 vs 2.37). Sandwich sd vs observed split: median ratio 0.76 now (the 3.7 factor is conservative); clustered sandwich did not calibrate better.
- r06_time_lepski: r05 + fourth Lepski step = 15 px window on +-50 ms (covariance x3 so sparse patches do not jump to it). QUICK 2.39 (40-120 px/s group 2.0 -> 1.5, sparse slow patches 13/98 worse). JUDGED 2.87 (best). Rec 20 5.3.
- (lab) tshort 40 ms, tsc 4, n0 (covariance inflation for few events): no gain (patch swapping). Final sigma 0.85: no gain.
- r07_sigma1: r06 with chain windows refined sigma 1.5 -> 1.0 px (instead of 1.0 -> 0.7). QUICK 2.37 (same total, but split in sparse/chaotic patches much lower, response a bit higher). JUDGED 2.49 (best): rec 20 4.0, uneven 10.9 (patch 111 no longer leaks). Timing 135 ms in the judge (machine shared) - must check speed.
- (lab) more final iterations (5): worse; directional Lepski (per covariance axis): 2.61 worse; no time taper (D=None): 2.95 worse (the taper also softens the +-100 ms edges for slow patches).
- r08_sigma1_fast: r07 cheaper (sigma 1.5 level on 1.5 px cells, <=8000 events per solve). JUDGED 2.55 (r07 2.49; same program within judge noise), 85 ms.
- (lab) selection at sigma 1.5: patch 44 picked a coarse-grid-corner candidate (-566 px/s) -> added filter: no candidates on the edge of the coarse velocity grid (no change on dev, safety). Mid window 30 px: no gain.
- r09_fixed_taper: r08 + fixed time taper (flat to 60 ms, 0 at 100 ms) for every speed; the tshort Lepski step handles changing motion. QUICK 2.33 (best). JUDGED 2.50.
- (lab) polarities merged into one image: QUICK 4.25 (spurious optima, response failures) - keep polarities separate.
- (lab) K=4 candidates or a third coarse weighting (14 px): identical results (candidate generation saturated).
- (lab) cscale 3, kappa 1.8, tsc 2: all within 0.04 of r09 (plateau).
- Hot pixels: dev patches contain isolated hyperactive pixels (e.g. 966 events on one pixel in 116) but they are not "own" here and never sat in the centre window; an injected static hot pixel at (3,-4) wrecked r09 (patch 50: 49.8 -> 2.8 px/s, response error 43). Filter: pixel with >= 20 events and >= 6x the mean of its 8 neighbours is dropped. Neutral on dev QUICK (2.33), fixes the injected cases.
- r10_hotpixel: r09 + hot-pixel filter. JUDGED 2.51 (r09 2.50): no cost on dev, protects against static sensor pixels on another camera.
- (lab) all chain windows ~13% smaller (24/18/13): QUICK 2.82 (worse, split); ~10% larger (28/22/16): 2.31 (response 0.47 vs 2.45, rest same).
- r11_wider_chain: chain 28 -> 22 -> 16. JUDGED 2.80: response and split in rec 20 fell (3.5 -> 0.7, 9.5 -> 2.3) but leak rose (5.1 -> 15.6, fast/uneven patches): the judge's leak punishes the wider windows. r10 stays best.
- r12_guarded: r10 + guards for degenerate input (all events removed by the hot filter, or < 10 ms span -> 0 instead of a grid corner). JUDGED 2.51 (identical to r10 on dev).
- (lab) Lepski softness tau 6: 2.56 worse; tau 1.5 (sharper): 2.30 (response 2.45 -> 1.31).
- (lab) extra Lepski step 20 px on +-50 ms: 2.53 worse.
- (lab) Lepski without the 26 px window (first=1): 2.62 worse.
- (lab) narrower coarse weightings (32/16): 3.24 worse. Selection/first window 22 px instead of 26 (P51): QUICK 2.55, fast group 4.2 -> 1.8 (103 fixed) but 40-120 worse (2.0 -> 3.0).
- r14_select22: selection/first window 22 px. JUDGED 2.10 (best by far): fast 2.1 (was 5.7), uneven 4.3 (was 11.1), rec 20 2.8. A tighter selection window picks the centre's basin in fast/uneven patches.
- Check of r14's gain: it is almost all patch 103 (answer (70,-1) instead of (214,15); with 8 own realizations 103 scores 46 vs 60, so partly real, mostly the judge's realization); 112 got worse (22 vs 17) through the 22 px chain window. Windows 20 (3.44) and 24 (2.45) for selection+chain: worse in QUICK.
- (lab) P54: select with 22 px, but chain 26 -> 20 -> 15 as before: QUICK 2.38, response 0.50, 112 back to r12's value, 103 -> (67,-1).
- r15_select22_chain26: JUDGED 1.96 (best). Rec 20 2.5, fast 2.0, uneven 3.8; rec 16/18 unchanged 1.6/1.7.
- (lab) selection window 20 or 18 (chain 26 kept): QUICK 3.10 / 2.71 (fast patches flip under pushes); mixed selection score (22 px + 26 px contrast): 2.52 (103 flips). 22 px is the sweet spot.

Final: r15_select22_chain26 (judged 1.96), r14_select22 (2.10), r12_guarded (2.51; r07 2.49 is the same design without hot-pixel filter and guards).
Summary of what mattered: native 200 ms / 128 px use; compact (not Gaussian) windows; converged coarse-to-fine Newton in every window; candidate basins from slice cross-correlation, refined with a move cap and chosen by self-energy-free contrast in a 22 px window; continuation chain 26 -> 20 -> 15 px with soft Lepski plus a +-50 ms step; sigma 1.0 final smoothing; fixed time taper.
