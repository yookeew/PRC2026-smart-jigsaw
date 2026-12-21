# Delay-dependent copying: inverse-probability-weights benchmark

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

## Setup

Semi-synthetic benchmark: delay-dependent copying and inverse-probability weights.

Question: when the chance that off-block is overwritten by the schedule depends on
the TRUE pushback delay (HSV, LIRF, LSZH all show this), the uncopied rows are a
selected sample, short of small delays. Does weighting the regressor by
1 / (1 - pi(d)) fix that, and what does it do to the leaderboard metric?

Real 2025 departures from airports where the swap scan found no copy (EDDF, EGLL,
LEMD) are the truth. Copies are planted with a known pi(true delay):
  flat : 15% everywhere                          (control: weights should do nothing)
  rome : 8% + 55% on small positive delays       (~60% at +1 min, as at LIRF)
  hsv  : 92% on small positive delays, 0 beyond  (as at HSV)
A copied row records BLOCK = SCHED, so its recorded taxi = takeoff - SCHED.

Pipeline mimicked (simplified, not the production feature set):
  echo rule      : |recorded BLOCK - SCHED| < 30 s  (same rule as fit_echo_classifier)
  classifier     : LightGBM P(echo | x)
  regressor      : LightGBM taxi on non-echo training rows, optionally weighted
  leaderboard    : y_hat = P(echo|x) * (T - SCHED) + (1 - P(echo|x)) * taxi_hat
Weights 1 / (1 - pi(d_obs)) on the uncopied rows, where d_obs is observed. pi is
either the planted one (oracle) or estimated from the hole: the airport's own
uncopied delay histogram against the other airports' shape scaled to its own
8..40 min level (the same peer-shape assumption as the HSV before/after).
pi is estimated on training months only.

Holdout = Jan + Jul 2025; train = the other ten months.

Usage: python research/swap_scan/ipw_bench.py [--raw data/raw] [--seeds 2]

Means over 3 airports x 2 planting seeds (6 airport-seed runs per row). RMSE and bias in seconds of taxi time. d_* = change against the unweighted regressor (negative = better). Weights are normalised to mean 1; w_max is after normalising, w_ess the Kish effective sample share.

## RMSE: leaderboard target (recorded) and reconstruction target (true)

| scenario | features | weights | w_max | w_ess | rmse_recorded | d_rmse_recorded | rmse_true_all | d_rmse_true_all | rmse_true_copied | d_rmse_true_copied |
|---|---|---|---|---|---|---|---|---|---|---|
| flat | base | hole | 2.11 | 0.93 | 767.31 | 0.08 | 281.67 | 0.31 | 281.64 | 0.19 |
| flat | base | hole_cap2.5 | 1.71 | 0.95 | 767.27 | 0.05 | 281.54 | 0.18 | 282.01 | 0.55 |
| flat | base | hole_cap5 | 2.11 | 0.93 | 767.31 | 0.08 | 281.67 | 0.31 | 281.64 | 0.19 |
| flat | base | hole_pos | 1.11 | 1.00 | 767.25 | 0.02 | 281.46 | 0.10 | 281.60 | 0.14 |
| flat | base | hole_pos_cap2.5 | 1.11 | 1.00 | 767.25 | 0.02 | 281.46 | 0.10 | 281.60 | 0.14 |
| flat | base | hole_pos_cap5 | 1.11 | 1.00 | 767.25 | 0.02 | 281.46 | 0.10 | 281.60 | 0.14 |
| flat | base | none | 1.00 | 1.00 | 767.22 | 0.00 | 281.36 | 0.00 | 281.46 | 0.00 |
| flat | base | oracle | 1.00 | 1.00 | 767.22 | 0.00 | 281.36 | 0.00 | 281.46 | 0.00 |
| flat | base | oracle_cap2.5 | 1.00 | 1.00 | 767.22 | 0.00 | 281.36 | 0.00 | 281.46 | 0.00 |
| flat | base | oracle_cap5 | 1.00 | 1.00 | 767.22 | 0.00 | 281.36 | 0.00 | 281.46 | 0.00 |
| flat | with_aobt3 | hole | 2.11 | 0.93 | 760.37 | 0.14 | 252.77 | 0.21 | 254.75 | 0.29 |
| flat | with_aobt3 | hole_cap2.5 | 1.71 | 0.95 | 760.35 | 0.11 | 252.54 | -0.02 | 254.74 | 0.29 |
| flat | with_aobt3 | hole_cap5 | 2.11 | 0.93 | 760.37 | 0.14 | 252.77 | 0.21 | 254.75 | 0.29 |
| flat | with_aobt3 | hole_pos | 1.11 | 1.00 | 760.19 | -0.04 | 252.39 | -0.17 | 254.51 | 0.06 |
| flat | with_aobt3 | hole_pos_cap2.5 | 1.11 | 1.00 | 760.19 | -0.04 | 252.39 | -0.17 | 254.51 | 0.06 |
| flat | with_aobt3 | hole_pos_cap5 | 1.11 | 1.00 | 760.19 | -0.04 | 252.39 | -0.17 | 254.51 | 0.06 |
| flat | with_aobt3 | none | 1.00 | 1.00 | 760.24 | 0.00 | 252.56 | 0.00 | 254.45 | 0.00 |
| flat | with_aobt3 | oracle | 1.00 | 1.00 | 760.24 | 0.00 | 252.56 | 0.00 | 254.45 | 0.00 |
| flat | with_aobt3 | oracle_cap2.5 | 1.00 | 1.00 | 760.24 | 0.00 | 252.56 | 0.00 | 254.45 | 0.00 |
| flat | with_aobt3 | oracle_cap5 | 1.00 | 1.00 | 760.24 | 0.00 | 252.56 | 0.00 | 254.45 | 0.00 |
| rome | base | hole | 2.24 | 0.90 | 611.93 | -0.24 | 281.93 | -0.35 | 265.28 | -3.01 |
| rome | base | hole_cap2.5 | 1.89 | 0.92 | 612.05 | -0.12 | 282.00 | -0.28 | 265.37 | -2.92 |
| rome | base | hole_cap5 | 2.24 | 0.90 | 611.93 | -0.24 | 281.93 | -0.35 | 265.28 | -3.01 |
| rome | base | hole_pos | 2.26 | 0.93 | 611.91 | -0.26 | 281.60 | -0.68 | 264.00 | -4.29 |
| rome | base | hole_pos_cap2.5 | 2.04 | 0.94 | 611.99 | -0.18 | 281.62 | -0.66 | 264.44 | -3.84 |
| rome | base | hole_pos_cap5 | 2.26 | 0.93 | 611.91 | -0.26 | 281.60 | -0.68 | 264.00 | -4.29 |
| rome | base | none | 1.00 | 1.00 | 612.17 | 0.00 | 282.28 | 0.00 | 268.29 | 0.00 |
| rome | base | oracle | 2.21 | 0.92 | 612.11 | -0.06 | 281.43 | -0.85 | 262.99 | -5.30 |
| rome | base | oracle_cap2.5 | 2.21 | 0.92 | 612.11 | -0.06 | 281.43 | -0.85 | 262.99 | -5.30 |
| rome | base | oracle_cap5 | 2.21 | 0.92 | 612.11 | -0.06 | 281.43 | -0.85 | 262.99 | -5.30 |
| rome | with_aobt3 | hole | 2.24 | 0.90 | 601.37 | 0.26 | 253.20 | -0.35 | 231.50 | -3.78 |
| rome | with_aobt3 | hole_cap2.5 | 1.89 | 0.92 | 601.42 | 0.31 | 253.19 | -0.36 | 231.55 | -3.73 |
| rome | with_aobt3 | hole_cap5 | 2.24 | 0.90 | 601.37 | 0.26 | 253.20 | -0.35 | 231.50 | -3.78 |
| rome | with_aobt3 | hole_pos | 2.26 | 0.93 | 601.33 | 0.22 | 252.70 | -0.85 | 229.91 | -5.37 |
| rome | with_aobt3 | hole_pos_cap2.5 | 2.04 | 0.94 | 601.42 | 0.30 | 252.82 | -0.72 | 230.45 | -4.83 |
| rome | with_aobt3 | hole_pos_cap5 | 2.26 | 0.93 | 601.33 | 0.22 | 252.70 | -0.85 | 229.91 | -5.37 |
| rome | with_aobt3 | none | 1.00 | 1.00 | 601.11 | 0.00 | 253.55 | 0.00 | 235.28 | 0.00 |
| rome | with_aobt3 | oracle | 2.21 | 0.92 | 601.37 | 0.26 | 252.67 | -0.88 | 229.25 | -6.03 |
| rome | with_aobt3 | oracle_cap2.5 | 2.21 | 0.92 | 601.37 | 0.26 | 252.67 | -0.88 | 229.25 | -6.03 |
| rome | with_aobt3 | oracle_cap5 | 2.21 | 0.92 | 601.37 | 0.26 | 252.67 | -0.88 | 229.25 | -6.03 |
| hsv | base | hole | 7.67 | 0.68 | 291.19 | 0.63 | 282.50 | -0.56 | 258.68 | -9.02 |
| hsv | base | hole_cap2.5 | 2.14 | 0.91 | 290.64 | 0.08 | 282.49 | -0.57 | 263.04 | -4.66 |
| hsv | base | hole_cap5 | 4.09 | 0.80 | 291.21 | 0.65 | 282.72 | -0.34 | 260.20 | -7.50 |
| hsv | base | hole_pos | 8.46 | 0.66 | 291.39 | 0.83 | 282.44 | -0.62 | 257.28 | -10.42 |
| hsv | base | hole_pos_cap2.5 | 2.31 | 0.94 | 290.71 | 0.15 | 282.33 | -0.73 | 262.24 | -5.46 |
| hsv | base | hole_pos_cap5 | 4.44 | 0.81 | 291.20 | 0.63 | 282.42 | -0.64 | 258.67 | -9.03 |
| hsv | base | none | 1.00 | 1.00 | 290.56 | 0.00 | 283.06 | 0.00 | 267.70 | 0.00 |
| hsv | base | oracle | 9.57 | 0.59 | 291.17 | 0.60 | 281.95 | -1.11 | 255.22 | -12.49 |
| hsv | base | oracle_cap2.5 | 2.32 | 0.93 | 290.76 | 0.20 | 282.30 | -0.76 | 261.38 | -6.33 |
| hsv | base | oracle_cap5 | 4.43 | 0.79 | 291.20 | 0.63 | 282.25 | -0.81 | 257.21 | -10.49 |
| hsv | with_aobt3 | hole | 7.67 | 0.68 | 260.25 | 0.39 | 253.45 | -1.16 | 216.76 | -13.45 |
| hsv | with_aobt3 | hole_cap2.5 | 2.14 | 0.91 | 259.99 | 0.14 | 253.86 | -0.75 | 222.29 | -7.92 |
| hsv | with_aobt3 | hole_cap5 | 4.09 | 0.80 | 260.14 | 0.29 | 253.59 | -1.02 | 218.69 | -11.52 |
| hsv | with_aobt3 | hole_pos | 8.46 | 0.66 | 260.07 | 0.22 | 253.00 | -1.61 | 215.09 | -15.12 |
| hsv | with_aobt3 | hole_pos_cap2.5 | 2.31 | 0.94 | 259.60 | -0.25 | 253.20 | -1.41 | 220.68 | -9.53 |
| hsv | with_aobt3 | hole_pos_cap5 | 4.44 | 0.81 | 260.10 | 0.25 | 253.27 | -1.34 | 217.20 | -13.01 |
| hsv | with_aobt3 | none | 1.00 | 1.00 | 259.85 | 0.00 | 254.61 | 0.00 | 230.21 | 0.00 |
| hsv | with_aobt3 | oracle | 9.57 | 0.59 | 260.47 | 0.61 | 253.14 | -1.48 | 213.13 | -17.08 |
| hsv | with_aobt3 | oracle_cap2.5 | 2.32 | 0.93 | 259.79 | -0.06 | 253.28 | -1.34 | 219.70 | -10.51 |
| hsv | with_aobt3 | oracle_cap5 | 4.43 | 0.79 | 260.14 | 0.29 | 253.06 | -1.55 | 215.95 | -14.26 |

## Bias of the reconstructed true taxi, by true pushback delay (min)

| scenario | features | weights | bias_true_all | bias_true_copied | bias_true_d<=0 | bias_true_d0-3 | bias_true_d3-7 | bias_true_d7-15 | bias_true_d>15 |
|---|---|---|---|---|---|---|---|---|---|
| flat | base | hole | 2.3 | 3.1 | -59.5 | -33.7 | -15.2 | 16.7 | 60.8 |
| flat | base | hole_cap2.5 | 1.9 | 2.9 | -60.8 | -34.4 | -15.5 | 16.5 | 60.8 |
| flat | base | hole_cap5 | 2.3 | 3.1 | -59.5 | -33.7 | -15.2 | 16.7 | 60.8 |
| flat | base | hole_pos | -1.6 | -0.6 | -67.3 | -45.0 | -20.4 | 15.0 | 60.2 |
| flat | base | hole_pos_cap2.5 | -1.6 | -0.6 | -67.3 | -45.0 | -20.4 | 15.0 | 60.2 |
| flat | base | hole_pos_cap5 | -1.6 | -0.6 | -67.3 | -45.0 | -20.4 | 15.0 | 60.2 |
| flat | base | none | -2.2 | -1.1 | -66.3 | -44.1 | -21.3 | 13.6 | 59.1 |
| flat | base | oracle | -2.2 | -1.1 | -66.3 | -44.1 | -21.3 | 13.6 | 59.1 |
| flat | base | oracle_cap2.5 | -2.2 | -1.1 | -66.3 | -44.1 | -21.3 | 13.6 | 59.1 |
| flat | base | oracle_cap5 | -2.2 | -1.1 | -66.3 | -44.1 | -21.3 | 13.6 | 59.1 |
| flat | with_aobt3 | hole | 4.8 | 5.3 | -50.0 | -18.8 | -0.7 | 18.9 | 48.5 |
| flat | with_aobt3 | hole_cap2.5 | 4.5 | 4.9 | -51.4 | -19.5 | -0.8 | 18.9 | 48.5 |
| flat | with_aobt3 | hole_cap5 | 4.8 | 5.3 | -50.0 | -18.8 | -0.7 | 18.9 | 48.5 |
| flat | with_aobt3 | hole_pos | 1.0 | 1.6 | -58.5 | -30.2 | -5.2 | 17.8 | 48.0 |
| flat | with_aobt3 | hole_pos_cap2.5 | 1.0 | 1.6 | -58.5 | -30.2 | -5.2 | 17.8 | 48.0 |
| flat | with_aobt3 | hole_pos_cap5 | 1.0 | 1.6 | -58.5 | -30.2 | -5.2 | 17.8 | 48.0 |
| flat | with_aobt3 | none | 0.7 | 1.2 | -57.4 | -29.1 | -6.0 | 16.3 | 47.4 |
| flat | with_aobt3 | oracle | 0.7 | 1.2 | -57.4 | -29.1 | -6.0 | 16.3 | 47.4 |
| flat | with_aobt3 | oracle_cap2.5 | 0.7 | 1.2 | -57.4 | -29.1 | -6.0 | 16.3 | 47.4 |
| flat | with_aobt3 | oracle_cap5 | 0.7 | 1.2 | -57.4 | -29.1 | -6.0 | 16.3 | 47.4 |
| rome | base | hole | 1.2 | -12.7 | -56.4 | -32.6 | -18.4 | 11.2 | 58.6 |
| rome | base | hole_cap2.5 | 0.6 | -13.5 | -57.4 | -33.4 | -19.3 | 10.7 | 58.2 |
| rome | base | hole_cap5 | 1.2 | -12.7 | -56.4 | -32.6 | -18.4 | 11.2 | 58.6 |
| rome | base | hole_pos | -2.8 | -19.9 | -64.4 | -44.1 | -23.9 | 9.4 | 58.0 |
| rome | base | hole_pos_cap2.5 | -3.1 | -20.2 | -63.9 | -44.2 | -24.8 | 8.9 | 57.8 |
| rome | base | hole_pos_cap5 | -2.8 | -19.9 | -64.4 | -44.1 | -23.9 | 9.4 | 58.0 |
| rome | base | none | -4.7 | -19.2 | -56.6 | -37.4 | -30.3 | -1.9 | 54.3 |
| rome | base | oracle | -3.0 | -19.8 | -66.0 | -44.5 | -22.2 | 12.0 | 57.8 |
| rome | base | oracle_cap2.5 | -3.0 | -19.8 | -66.0 | -44.5 | -22.2 | 12.0 | 57.8 |
| rome | base | oracle_cap5 | -3.0 | -19.8 | -66.0 | -44.5 | -22.2 | 12.0 | 57.8 |
| rome | with_aobt3 | hole | 3.7 | -3.8 | -47.6 | -17.5 | -4.0 | 14.3 | 46.5 |
| rome | with_aobt3 | hole_cap2.5 | 3.2 | -4.5 | -48.5 | -18.3 | -5.1 | 13.8 | 46.4 |
| rome | with_aobt3 | hole_cap5 | 3.7 | -3.8 | -47.6 | -17.5 | -4.0 | 14.3 | 46.5 |
| rome | with_aobt3 | hole_pos | -0.2 | -11.1 | -55.6 | -29.6 | -9.7 | 12.8 | 46.2 |
| rome | with_aobt3 | hole_pos_cap2.5 | -0.4 | -11.4 | -55.3 | -29.7 | -10.7 | 12.4 | 46.2 |
| rome | with_aobt3 | hole_pos_cap5 | -0.2 | -11.1 | -55.6 | -29.6 | -9.7 | 12.8 | 46.2 |
| rome | with_aobt3 | none | -1.0 | -8.8 | -47.7 | -21.1 | -16.2 | 2.5 | 44.7 |
| rome | with_aobt3 | oracle | -0.1 | -10.8 | -56.9 | -29.4 | -7.7 | 14.4 | 46.5 |
| rome | with_aobt3 | oracle_cap2.5 | -0.1 | -10.8 | -56.9 | -29.4 | -7.7 | 14.4 | 46.5 |
| rome | with_aobt3 | oracle_cap5 | -0.1 | -10.8 | -56.9 | -29.4 | -7.7 | 14.4 | 46.5 |
| hsv | base | hole | 0.2 | -29.4 | -53.9 | -31.5 | -20.8 | 7.4 | 56.6 |
| hsv | base | hole_cap2.5 | -0.7 | -28.3 | -50.4 | -28.2 | -25.2 | 0.7 | 55.6 |
| hsv | base | hole_cap5 | -0.1 | -29.3 | -52.0 | -30.4 | -22.9 | 5.3 | 56.3 |
| hsv | base | hole_pos | -4.2 | -40.4 | -62.0 | -44.3 | -27.4 | 5.2 | 56.0 |
| hsv | base | hole_pos_cap2.5 | -5.0 | -39.9 | -56.4 | -41.2 | -33.0 | -1.1 | 54.8 |
| hsv | base | hole_pos_cap5 | -4.6 | -41.0 | -59.8 | -43.8 | -30.6 | 3.3 | 55.8 |
| hsv | base | none | -5.6 | -33.8 | -50.3 | -32.8 | -34.2 | -11.3 | 52.0 |
| hsv | base | oracle | -4.3 | -39.8 | -64.0 | -44.3 | -24.7 | 7.4 | 55.5 |
| hsv | base | oracle_cap2.5 | -5.0 | -39.6 | -56.9 | -41.1 | -32.5 | -0.4 | 54.8 |
| hsv | base | oracle_cap5 | -4.5 | -40.4 | -60.7 | -43.6 | -28.8 | 4.7 | 55.6 |
| hsv | with_aobt3 | hole | 3.2 | -13.9 | -44.5 | -16.5 | -7.2 | 11.0 | 45.5 |
| hsv | with_aobt3 | hole_cap2.5 | 2.7 | -11.8 | -40.4 | -11.7 | -12.4 | 5.3 | 44.9 |
| hsv | with_aobt3 | hole_cap5 | 3.0 | -13.5 | -42.6 | -15.0 | -9.6 | 9.2 | 45.6 |
| hsv | with_aobt3 | hole_pos | -0.9 | -24.7 | -52.4 | -29.2 | -13.4 | 9.4 | 45.4 |
| hsv | with_aobt3 | hole_pos_cap2.5 | -1.4 | -23.5 | -46.6 | -24.7 | -20.2 | 3.9 | 44.4 |
| hsv | with_aobt3 | hole_pos_cap5 | -1.3 | -25.2 | -50.6 | -28.3 | -16.8 | 7.7 | 45.2 |
| hsv | with_aobt3 | none | -1.2 | -15.1 | -39.9 | -12.7 | -21.8 | -6.2 | 43.0 |
| hsv | with_aobt3 | oracle | -1.2 | -24.1 | -54.7 | -29.3 | -11.0 | 10.8 | 44.9 |
| hsv | with_aobt3 | oracle_cap2.5 | -1.5 | -23.4 | -47.5 | -24.9 | -19.4 | 4.4 | 44.5 |
| hsv | with_aobt3 | oracle_cap5 | -1.3 | -24.6 | -51.5 | -28.1 | -15.2 | 8.7 | 44.7 |

## Selection-induced bias, by true pushback delay (min)

The bias above includes ordinary regression to the mean, which is present with no copying at all: a conditional-mean model over-predicts short true values and under-predicts long ones. Subtracting the flat / unweighted bias for the same feature set leaves the part caused by delay-dependent copying, plus whatever the weights add.

| scenario | features | weights | sel_bias_d<=0 | sel_bias_d0-3 | sel_bias_d3-7 | sel_bias_d7-15 | sel_bias_d>15 |
|---|---|---|---|---|---|---|---|
| flat | base | hole | 6.8 | 10.4 | 6.1 | 3.1 | 1.6 |
| flat | base | hole_cap2.5 | 5.5 | 9.7 | 5.8 | 2.9 | 1.7 |
| flat | base | hole_cap5 | 6.8 | 10.4 | 6.1 | 3.1 | 1.6 |
| flat | base | hole_pos | -1.0 | -0.9 | 0.9 | 1.4 | 1.1 |
| flat | base | hole_pos_cap2.5 | -1.0 | -0.9 | 0.9 | 1.4 | 1.1 |
| flat | base | hole_pos_cap5 | -1.0 | -0.9 | 0.9 | 1.4 | 1.1 |
| flat | base | none | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| flat | base | oracle | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| flat | base | oracle_cap2.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| flat | base | oracle_cap5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| flat | with_aobt3 | hole | 7.4 | 10.3 | 5.3 | 2.6 | 1.0 |
| flat | with_aobt3 | hole_cap2.5 | 6.0 | 9.6 | 5.3 | 2.6 | 1.1 |
| flat | with_aobt3 | hole_cap5 | 7.4 | 10.3 | 5.3 | 2.6 | 1.0 |
| flat | with_aobt3 | hole_pos | -1.1 | -1.1 | 0.8 | 1.5 | 0.6 |
| flat | with_aobt3 | hole_pos_cap2.5 | -1.1 | -1.1 | 0.8 | 1.5 | 0.6 |
| flat | with_aobt3 | hole_pos_cap5 | -1.1 | -1.1 | 0.8 | 1.5 | 0.6 |
| flat | with_aobt3 | none | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| flat | with_aobt3 | oracle | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| flat | with_aobt3 | oracle_cap2.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| flat | with_aobt3 | oracle_cap5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| rome | base | hole | 9.9 | 11.5 | 2.8 | -2.4 | -0.5 |
| rome | base | hole_cap2.5 | 8.9 | 10.7 | 1.9 | -2.9 | -0.9 |
| rome | base | hole_cap5 | 9.9 | 11.5 | 2.8 | -2.4 | -0.5 |
| rome | base | hole_pos | 1.9 | -0.1 | -2.6 | -4.2 | -1.2 |
| rome | base | hole_pos_cap2.5 | 2.4 | -0.1 | -3.6 | -4.8 | -1.3 |
| rome | base | hole_pos_cap5 | 1.9 | -0.1 | -2.6 | -4.2 | -1.2 |
| rome | base | none | 9.7 | 6.7 | -9.0 | -15.5 | -4.9 |
| rome | base | oracle | 0.3 | -0.4 | -0.9 | -1.6 | -1.4 |
| rome | base | oracle_cap2.5 | 0.3 | -0.4 | -0.9 | -1.6 | -1.4 |
| rome | base | oracle_cap5 | 0.3 | -0.4 | -0.9 | -1.6 | -1.4 |
| rome | with_aobt3 | hole | 9.8 | 11.6 | 2.0 | -2.0 | -1.0 |
| rome | with_aobt3 | hole_cap2.5 | 8.9 | 10.8 | 0.9 | -2.4 | -1.0 |
| rome | with_aobt3 | hole_cap5 | 9.8 | 11.6 | 2.0 | -2.0 | -1.0 |
| rome | with_aobt3 | hole_pos | 1.8 | -0.5 | -3.7 | -3.4 | -1.2 |
| rome | with_aobt3 | hole_pos_cap2.5 | 2.1 | -0.6 | -4.7 | -3.8 | -1.2 |
| rome | with_aobt3 | hole_pos_cap5 | 1.8 | -0.5 | -3.7 | -3.4 | -1.2 |
| rome | with_aobt3 | none | 9.7 | 8.0 | -10.2 | -13.7 | -2.7 |
| rome | with_aobt3 | oracle | 0.5 | -0.3 | -1.7 | -1.8 | -0.9 |
| rome | with_aobt3 | oracle_cap2.5 | 0.5 | -0.3 | -1.7 | -1.8 | -0.9 |
| rome | with_aobt3 | oracle_cap5 | 0.5 | -0.3 | -1.7 | -1.8 | -0.9 |
| hsv | base | hole | 12.4 | 12.6 | 0.5 | -6.2 | -2.5 |
| hsv | base | hole_cap2.5 | 15.9 | 15.8 | -3.9 | -12.9 | -3.6 |
| hsv | base | hole_cap5 | 14.3 | 13.7 | -1.7 | -8.3 | -2.9 |
| hsv | base | hole_pos | 4.3 | -0.3 | -6.1 | -8.4 | -3.1 |
| hsv | base | hole_pos_cap2.5 | 9.9 | 2.9 | -11.8 | -14.7 | -4.3 |
| hsv | base | hole_pos_cap5 | 6.5 | 0.2 | -9.3 | -10.3 | -3.4 |
| hsv | base | none | 16.0 | 11.3 | -13.0 | -24.9 | -7.2 |
| hsv | base | oracle | 2.3 | -0.2 | -3.4 | -6.2 | -3.6 |
| hsv | base | oracle_cap2.5 | 9.4 | 2.9 | -11.3 | -14.1 | -4.3 |
| hsv | base | oracle_cap5 | 5.6 | 0.5 | -7.6 | -9.0 | -3.5 |
| hsv | with_aobt3 | hole | 12.9 | 12.6 | -1.1 | -5.3 | -1.9 |
| hsv | with_aobt3 | hole_cap2.5 | 16.9 | 17.4 | -6.4 | -10.9 | -2.5 |
| hsv | with_aobt3 | hole_cap5 | 14.8 | 14.1 | -3.6 | -7.1 | -1.8 |
| hsv | with_aobt3 | hole_pos | 5.0 | -0.1 | -7.4 | -6.9 | -2.0 |
| hsv | with_aobt3 | hole_pos_cap2.5 | 10.8 | 4.4 | -14.2 | -12.4 | -3.0 |
| hsv | with_aobt3 | hole_pos_cap5 | 6.8 | 0.8 | -10.8 | -8.5 | -2.2 |
| hsv | with_aobt3 | none | 17.5 | 16.4 | -15.8 | -22.5 | -4.5 |
| hsv | with_aobt3 | oracle | 2.7 | -0.2 | -5.0 | -5.5 | -2.5 |
| hsv | with_aobt3 | oracle_cap2.5 | 9.9 | 4.2 | -13.4 | -11.9 | -2.9 |
| hsv | with_aobt3 | oracle_cap5 | 5.9 | 1.0 | -9.2 | -7.6 | -2.7 |

## Estimated copy probability vs planted

![pi curves](pi_curves.png)

