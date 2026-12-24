# Log
- r01_recentre: s4 + central star position refit on cleaned stamp, template at sub-pixel position. 0.1891 (worse than s4 0.1820). Free centre drifts onto blended neighbours; keep the centre fixed.
- r02_shape_covariance: s4 + covariance term f^2*(shift 0.1px, width 3%) for the star's own shape mismatch, iterated on f. 0.1758. Bright stars get flatter weights; diagnostic: high-clutter GLS weights are very sensitive to real-star shape.
- r03_shape_aware_clean: r02 + cleaning with ALPHA=5% model noise in weights and detection threshold. 0.1790 (worse, bias +0.035): neighbours close to the star are real and must be found; do not desensitise detection near the star.
- r04_moment_clutter: r02 with clutter level from a moment estimate (excess filtered variance) instead of the tuned power law. 0.1813 (worse; split noise up, the moment estimate overshoots c). Keep s4's mapping.
- r05_plane_box13: r02 with 13x13 box and plane background. 0.1760 (= r02). Background model of the final filter is not the limit.
- (diagnostic, no judge) pixel noise correlation from stamp residuals: lag-1 ~0.4, diagonal ~0.17 -> Gaussian correlation with sigma ~0.52 px.
- r06_correlated_noise: r02 + measured pixel-noise correlation in the filter covariance. 0.1750 (small gain, split noise down 0.168->0.160 in faint stars).
- r07_weighted_neighbour_fit: r06 + neighbour fit weighted by 1/sqrt(sd^2+(5% model)^2), detection unchanged. 0.1720 (bright 0.152->0.144, least crowded 0.082->0.073). Shape mismatch of bright stars must not steer the neighbour fluxes.
- r08_neighbour_residual_variance: r07 + 5% of subtracted neighbour model as extra per-pixel variance in the final filter. 0.1727 (no gain). Residuals of subtracted neighbours are not the limit.
- r09_closer_neighbours: r07 with DMIN 1.5. 0.1778 (worse): neighbours closer than ~2 px trade light with the centre star.
- r10_more_clutter: r07 with clutter level x2. 0.1742 (worse; crowded bias down but faint split noise up). Clutter mapping of s4 stays.
- r11_larger_shape_term: r07 with shape allowance doubled (0.2 px, 6%). 0.1824 (much worse, crowded bias +0.09): too flat weights admit blended light. The stated "few percent" is about right.
- r12_wider_clean: r07 with neighbour fit 19x19 / search 25x25. 0.1743 (worse, bias up). Cleaning far away adds nothing.
- r13_smaller_shape_term: r07 with shape allowance 0.06 px, 2%. 0.1711 (best, but only 0.001 below r07: within sample noise; r07 with the stated "few percent" is the less tuned choice).
(continued after coordinator request)
- r14_joint_neighbour_filter: r13 + neighbours within 7 px as free template columns in the final GLS filter. 0.1720 (no gain): re-estimating neighbour light under the clutter covariance changes nothing.
- r15_ring_beyond_star: r13 with crowding statistic measured only beyond 7 px. 0.1712 (= r13). The star residual did not inflate the clutter level.
- r16_deeper_detection: r13 with neighbour detection at 3 sigma. 0.1709 (= r13 within noise).
- r17_consistent_refit: r13 + second pass refitting neighbours with the centre held at the filtered light. 0.1752 (worse): the flat LS centre light in the cleaning is a better partner for the neighbour fit.
- r18_robust_pixels: r13 + 4-sigma outlier pixels in the box get inflated variance. 0.1709 (= r13). No unmodelled compact sources left that matter.
- r19_shift_only / r20_width_only: r13 with only one of the two shape terms. 0.1765 / 0.1735. Both terms carry weight; width matters most for isolated stars, shift for cluster 3.
- r21_elongation_modes: r13 + two elongation modes in the shape term. 0.1711 (= r13). Shift + width already capture the relevant mismatch.
- r22_combined: r13 + 3-sigma detection (r16) + robust pixels (r18). 0.1706 (best; differences among r13/r16/r18/r21/r22 are 0.0005, i.e. noise).
- r23_combined_stated_shape: r22 with shape allowance 0.1 px / 3 %. 0.1714. The shape-term size matters little between 2 and 3 %; doubling it (r11) hurts.
Summary: 23 of 24 runs used. Plateau ~0.171 from s4 0.1820. Gains came from (1) star-shape covariance scaling with f^2, (2) model-weighted neighbour fit, (3) measured pixel-noise correlation. Crowded-third bias (+0.065) remained untouched by every change.
