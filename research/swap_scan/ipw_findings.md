## Findings

Means over 3 airports (EDDF, EGLL, LEMD) x 2 planting seeds. Holdout = Jan + Jul 2025. All numbers are seconds of taxi time.

**1. Leaderboard metric: the weights do not help.** Against the recorded label, every weighted variant is within -0.3 / +0.8 s of the unweighted regressor, against an RMSE of 260-770 s, and most are slightly worse. The mixture prediction needs E[true | x, not copied], which the unweighted regressor already estimates. Keep the production submission unweighted.

**2. Reconstruction of the true taxi: the bias is real and the weights remove most of it.**
- **Selection bias.** Without weights, delay-dependent copying leaves the regressor too high for true delays <= 3 min (+7 to +17 s) and too low for 3-15 min (-9 to -25 s), on top of ordinary regression to the mean.
- **Oracle weights** cut that to within about 6 s in every bin.
- **Estimated weights.** The positive-delay hole estimate (`hole_pos`) gets most of the way: residual -3 to -8 s in 3-15 min, about 0 for 0-3 min.
- **Overall effect is small:** -0.6 to -1.6 s RMSE on all rows. On the copied rows, whose truth is what's missing in practice, it is -4 to -15 s, i.e. 2-7%. `hole_pos` recovers about 80% of the oracle gain.

**3. The hole estimator must be restricted to positive delays.** Unrestricted, it reads differences between airports in how often they push back early as copying (pi up to 0.75 at negative delays at EDDF), even in the flat control. That over-corrects small delays by +10 to +13 s. Restricted to delays >= 0 (the HSV / LIRF / LSZH pattern), it is nearly harmless in the flat control (w_max 1.11, changes of 0.2 s or less). This restriction is part of the identification assumption and should be stated with it: copying absorbs late pushbacks only, and the airport's delay shape matches its peers beyond 8 min.

**4. `AOBT_3` as a feature does not make the copying ignorable.** The selection bias is as large with `AOBT_3` in the features as without (-14 to -23 s in 7-15 min). `AOBT_3` is too noisy a proxy for the true pushback delay, so the weights are still needed.

**5. Capping matters only at HSV-like strengths.**
- **Rome-like:** weights stay at or below about 2.3, the caps never bind, and the effective sample share is 0.92-0.93.
- **HSV-like:** raw weights reach 8.5-9.6 (effective sample share 0.59-0.66).
  - Cap 5 keeps about 85% of the copied-row gain.
  - Cap 2.5 keeps 55-65% and is the least harmful on the recorded metric.

Recommended default: cap 5, and report the cap-2.5 result alongside it.

**Scope.** Simplified feature set (13 features, not the production ~180) and a 300-round LightGBM. The comparisons are between weighting schemes on identical inputs, so they transfer; the absolute RMSEs do not. Two seeds per airport: differences below about 0.5 s on the recorded metric are noise.
