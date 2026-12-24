# log (judged = official judge; "check" = my own work/ev.py on windows_dev, ways 0/2, step 2 unless noted)

Baselines: s1 0.3170, s2 0.3234, s3 0.3988 (judged). My check reproduces s1 at 0.320.
Findings before r-files: score = mean over samples of sqrt(resp+leak+split) capped at 2; shear windows (dif>0.5, 1/3 of samples)
contribute ~60% of error, mostly through ~15% capped failures (mode flips between halves / pushes). Uniform fast windows: response
error is estimator noise amplified by |v|/|d| (~2-5x); wider windows reduce it (sigma 5 -> 8: 0.235 -> 0.15).
G subtraction helps shear a lot but adds push noise (G-F texture is pushed by the judge). Blur 0.6 better than 0 or 1.0.

r01_bgsub_smooth_lk: G removed, high-pass + blur 1.0, one affine LK sigma 6 from wide correlation. check 0.326 (way 0). Not judged.
r02_dense_layers: dense per-pixel LK field from correlation-peak candidates. check 0.438. Dense fields wander in shear; dropped.
r03_dense_multistart: dense LK per candidate, per-pixel cost selection. check 0.365. Still worse than one affine window.
r04_narrow_multistart_lepski: dv2 (narrow sigma-6 correlation candidates, multi-start affine LK sigma 5, lowest centre cost) + Lepski widening to 8,12 (kappa 2). check 0.2865. JUDGED 0.2781 (way 3 worst). First gain over s1 (0.317). B010 0.53, B013 0.53 worst; jet exit many-particles split 0.67.
dv3 (dev): selection cost = centre cost (sigma 5) + context cost (sigma 10-15), candidates also from a wide (sigma 12) correlation:
  check 0.2856 -> 0.247 (shear mean 0.565 -> 0.43). Halves no longer pick far-off junk peaks as often.
  Note: check noise is large: one sample flipping to the 2 px cap moves the step-2 score by ~0.013. Use step 1 for decisions.
dv5 (dev): batched multi-start LK (faster, same answers). Subsampled context cost flipped 3 fragile samples (+0.015): noise, not signal.
r05_context_cost_infoscale: dv5 = r04 + wide-correlation candidates + context cost (sigma 12) in selection + base window grows 5->7->9 when s.e.>0.15. check(step1) 0.2496. JUDGED 0.2496, 62.7 ms (slightly too slow). Gains in F001 (0.205->0.123), B008-B013. Remaining: jet exit many-particles split 0.52 / leak 0.41.
dv5 K=6 narrow + 3 wide candidates, pruning junk starts after 4 LK iterations (identical answers, faster): check 0.2439 (from 0.2496), 47 ms. Pushes had moved a junk peak into the +-12 search box and pushed the right peak out of the top-4.
r06_more_starts_pruned: frozen dv5 K=6/KW=3/prune. JUDGED 0.2439, 46 ms (check identical 0.2439).
dv5 QUAD (quadratic field in the Lepski widening passes): check 0.2535 (worse, slower). Dropped.
dv5 CF=1 (coarse-to-fine: every start first converges on images blurred by 1.5 px with a sigma-6 window, then fine LK): check 0.2036 (from 0.2439)! The true mode in shear/noisy windows was often not in any correlation peak's fine basin. CF=2 (union of fine-only and coarse starts) 0.2064.
r07_coarse_to_fine_starts: JUDGED 0.2023 but 71 ms (too slow). F001 worse (0.123->0.192, response). Strided wide LK: answers change ~0.02, only 11% faster: dropped.
CPU timing (process_time): r04 41, r05 45, r06 38, r07 32 ms per call. Judge ms is wall time and swings with the load of the shared machine (r07 judged 71 ms), so r07 is not really slow.
dv5 sweeps (step 1): KAP 3 0.2036 (=; uniform better, shear worse), SM 0.8 0.254 (blur hurts badly), HP 3 0.2103.
dv6 ENS=0.5 (average with an arcsinh-compressed second pass): 0.2006 (small). SM 0.45: 0.1884 (!) less blur is better now.
SM sweep (step 1): 0 0.2009, 0.3 0.2055, 0.45 0.1884, 0.6 0.2036, 0.8 0.254. Non-monotone: shear flips dominate the differences; uniform windows prefer 0.3-0.45.
r08_less_blur: r07 with blur 0.45. JUDGED 0.1884 (32 ms wall, 39 ms cpu).
dv7 TAPER (window weights cut to the central +-13 box): 0.2239 / 0.2387 when also on wide windows. Much worse: information outside the box matters more than leak. Dropped.
dv7 coarse blur 2.2: 0.2231 (worse); two-level coarse (blur 3 then 1.5): 0.1978 (uniform better, shear worse). Added SEEDOFF to my check: other random pushes/halves, to tell real gains from seed luck.
Seed check (SEEDOFF=1000): SM 0.45 0.2179, SM 0.6 0.2184 -> the SM gain on the judge seeds was mostly seed luck. Noise between seed sets ~0.015.
dv8 MAXD=12 (reject solutions beyond the +-12 px search range): seeds 0/1000 0.1884/0.2134 vs base 0.1884/0.2179 -> keep. CMAX=0.6 (bad match -> bigger base window): 0.1867/0.2184, no clear gain.
dv8 ENS=0.5: seeds 0/1000 0.1936/0.2154; KAP 3: 0.1931/0.2169; base 0.1884/0.2134 -> both rejected.
Lepski ladder: 8,12,17 0.1902/0.2136; 7,10,14 0.1889/0.2074 (base 8,12: 0.1884/0.2134).
3-seed means (0/1000/2000): base 8,12 0.2053; 7,10,14 0.2038; 6.5..14 0.2060 -> ladder is not a lever (noise +-0.013 between seeds).
KAP 1.4: 0.1887/0.2212/0.2161 mean 0.2087 (worse than kappa 2, 0.2053).
RC (Cauchy scale) 2: mean 0.2085, 5: 0.2049 vs 3: 0.2053 -> no lever.
SHR=0.5 (soft shrinkage of weak residual texture): 0.1977/0.2327/0.2197 -> worse, dropped.
r09_range_guard: JUDGED 0.1884 (identical to r08 on judge seeds; better on seed 1000).
dv11 BWD=0.5 (average with a backward estimate: B resampled around the forward answer is the template, A is warped; Lepski chain run again): 0.1846/0.2089/0.2075 mean 0.2003 vs 0.2053 -> gain on all 3 seeds.
r10_forward_backward: JUDGED 0.1846, 44 ms cpu (34 ms wall).
with BWD: SW 6 0.1799/0.2122/0.2077 mean 0.1999 (= SW 5 0.2003); SW 4.3 mean 0.2076 (worse).
dv11 CFS=8 (coarse-stage window sigma 8 instead of 6): 0.1768/0.1763/0.1828 mean 0.1786 vs 0.2003 -> big real gain.
CFS=11: 0.1976/0.1883/0.1886 mean 0.1915 (worse than 8).
r11_wide_coarse_basin (CFS 8): JUDGED 0.1780 (way 2 = cubic push now worst), 38.5 ms cpu.
Coarse tuning around r11 (3 seeds): CFS 9.5 mean 0.1848, CFS 8+CFB 2 0.1814, CFS 7 worse (0.1788/0.1948/..); CFS 8 CFB 1.5 (0.1786) stays.
dv12 union of coarse sigma 8 and 5: seed 0 0.1844 (vs 0.1768), stopped.
MAXD 9.5 (task prior: displacements up to ~7.5 px): seeds 0/1000 identical to MAXD 12 -> no effect.
On r11 base: K=9/KW=4 mean 0.1784 (= 0.1786); SM 0.6 0.1920/0.1922 (worse).
dv13 GRIDS=4.5 (fixed ring of 6 starts + zero added before the coarse stage): fixes sample 152 but 0.1838/0.1794 vs 0.1768/0.1763 -> rejected.
SEMAX 0.11: 0.1901/0.2007 (worse).
SEMAX 0.2: seed 0 0.1827 (worse); 0.15 stays.
dv14 CC=1 (selection cost also includes the match of the blurred images in the sigma-8 coarse window): 0.1735/0.1756/0.1818 mean 0.1770 vs 0.1786 -> small, consistent.
r12_coarse_cost_selection: JUDGED 0.1747 (best so far; 50 ms wall under load).
CC=2: 0.1728/0.1820/0.1818 mean 0.1789; CC=1 S2=0: 0.1732/0.1877/0.1772 mean 0.1794 -> r12 (CC=1, S2=12) stays best (0.1770).
r13_more_starts_coarse_cost (K 9, KW 4, CC 1): JUDGED 0.1736.
r13 config seeds 1000/2000: 0.1747/0.1819 (mean with seed 0 ~0.1764 vs r12 0.1770).
dv15 CCS=6 (coarse selection cost in a sigma-6 window, less surroundings): 0.1718/0.1800/0.1776 mean 0.1765 (= r13 config 0.1764).
r14_compact_coarse_cost: JUDGED 0.1726 (best on judge seeds; 3-seed mean ties r13/r12).
r15_lepski_kappa25: JUDGED 0.1754, seed 1000 0.1816 (both worse than r14) -> kappa 2 stays.
r16_wider_highpass (HP 6): JUDGED 0.1721 but seed 1000 0.1914 vs 0.1800 -> judge-seed luck, not adopted.
r17_base_sigma6: JUDGED 0.1741, seed 1000 0.1890 -> worse.
r18_two_level_coarse (blur 3 then 1.5): JUDGED 0.1847, seed 1000 0.1964 -> worse.
r19_compressed_ensemble: JUDGED 0.1792, seed 1000 0.1836 -> worse.
FINAL choice (judge + my 3-seed check): r14 (judged 0.1726, 3-seed mean 0.1765), r13 (0.1736, 0.1764), r12 (0.1747, 0.1770).
Lessons: biggest gains came from removing catastrophic mode flips: context cost in selection (0.29->0.25), coarse-to-fine starts on
blurred images (0.244->0.204), wider coarse window (0.200->0.179); forward-backward averaging gave a small consistent gain. Parameter
tuning (blur, kappa, window sizes, Cauchy scale, high-pass) mostly moved scores within the +-0.015 seed noise; judge-seed gains
(SM 0.45, HP 6) often vanished on other push/half seeds.
