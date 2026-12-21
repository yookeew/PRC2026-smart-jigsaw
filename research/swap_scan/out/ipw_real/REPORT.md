# Real-data IPW check: calibration, hole estimate, holdout RMSE

Scripts: `research/swap_scan/calib_echo.py` (step 1) and `research/swap_scan/ipw_real.py` (steps 2a, 2b).
No pipeline file was modified, and nothing under `data/submissions/` was touched.

## Decisions carried into this report

- The submission stays **unweighted**. The leaderboard scores E[recorded taxi | x], and copied rows are
  part of what gets recorded.
- True-taxi reconstruction uses inverse-probability weights from the **positive-delays-only** hole
  estimate, capped at 5. Cap 2.5 is reported alongside it.
- The value-dependent classifier (old step 3) is skipped. Step 1 below supports that choice.
- The weights rest on two assumptions:
  - **copying only absorbs late pushbacks** (π(d) = 0 for d ≤ 0);
  - **the airport's delay shape matches its peers beyond 8 min.** The peer tail at 8–40 min is
    what scales the reference density.

## Step 1: is P(echo) calibrated across deciles of sched_to_takeoff?

Source: production CatBoost base, out-of-sample holdout (Jan + Jul 2025),
`cache/eval/cat_mixed_f4m_holdout_ev.parquet`. Observed echo means |d| < 30 s, which is the
classifier's own label. z uses the SE at the predicted rate. Full tables are in `../calib/REPORT.md`.

| airport | predicted | observed | max \|z\| over deciles | worst decile |
|---|---|---|---|---|
| LIRF | 16.18% | 16.74% | 2.9 | decile 9 (52–76 min): 6.0% predicted vs 7.4% observed |
| LSZH | 2.69% | 2.62% | 1.9 | decile 1 (≤ 10 min): 7.8% predicted vs 6.6% observed |

**The classifier is calibrated.** It follows the strong dependence on sched_to_takeoff:

- at LIRF, the echo rate goes from 9% in decile 1 up to 37.7% in decile 3 (15–18 min), and back
  down to 7–8% in deciles 7–10;
- at LSZH, it peaks at 12.3% in decile 2.

The gaps are at most 1.4 points. Because the classifier already follows the observed rate across
the full sched_to_takeoff range, there is no residual for a value-dependent classifier to pick up.

One gap: the **LSZH +180 s copy is not modelled**. Its label is |d − 180| ≤ 6 s, which lies outside
the |d| < 30 s echo label. That copy rate reaches 11.8% in decile 3 (14–17 min) and 8.9% in decile 4.
The LIRF copy180 column is just the natural density of d near 3 min: the scanner found no +180 spike
at LIRF.

## Step 2a: positive-only hole estimate, π by delay minute

Inputs:

- non-echo rows from the training months;
- peers: the 8 other DEP airports, with each peer's shape scaled to the target airport's own
  8–40 min tail;
- π is allowed on bins ≥ 1 min only.

The weight is 1/(1 − π). Full table, out to minute 14: `pi_hat.csv`.

| delay min | LIRF π | LIRF w | LSZH π (as trained) | LSZH w | LSZH π (copy180 rows removed) | w |
|---|---|---|---|---|---|---|
| 1 | 0.52 | 2.06 | 0.41 | 1.69 | 0.41 | 1.69 |
| 2 | 0.36 | 1.57 | 0.05 | 1.06 | 0.38 | 1.62 |
| 3 | 0.32 | 1.48 | 0.00 | 1.00 | 0.34 | 1.52 |
| 4 | 0.12 | 1.14 | **0.65** | **2.84** (2.5 at cap 2.5) | 0.65 | 2.84 |
| 5 | 0.09 | 1.10 | 0.24 | 1.32 | 0.24 | 1.32 |
| 6 | 0.27 | 1.37 | 0.04 | 1.04 | 0.04 | 1.04 |
| 7 | 0.22 | 1.29 | 0.04 | 1.04 | 0.04 | 1.04 |
| 8 | 0.20 | 1.25 | 0 | 1 | 0 | 1 |
| 9–10 | 0 | 1 | 0 | 1 | 0 | 1 |
| 11–13 | 0.18–0.20 | 1.22–1.26 | ≈0 | 1 | ≈0 | 1 |

How to read the table:

- **LIRF, 1–3 min.** This is a clear hole: 30–50% of short positive delays are missing from the
  non-echo rows. That fits the echo rule absorbing small late pushbacks, the same pattern as the HSV
  snapping in BTS.
- **LIRF, 6–8 and 11–13 min.** π of 0.18–0.27, separated by zeros at 9, 10 and 14 min. This
  alternating pattern is more likely a mismatch between LIRF's shape and its peers' than genuine
  copying, but the estimator cannot tell the two apart. The resulting weights are mild (≤ 1.37).
- **LSZH, bins 2–3, as trained.** These are filled up by the +180 copies: a copied row lands at
  d = 180 s and so sits in the 3-min bin. Removing the |d − 180| ≤ 6 s rows reveals a hole of
  0.34–0.38 there as well.
- **LSZH, 4 min.** 65% of this bin is missing in both variants. This says *where the +180 copy
  draws from*: flights whose true delay was about 4 min get recorded as exactly SCHED + 3 min.
  It matches the 4–5 min dip noted in `prc_findings.md`.
- **Caps.** The largest weight is 2.84, so **cap 5 never binds**: cap5 is identical to the raw
  weights. Cap 2.5 binds only on the LSZH 4-min bin.

## Step 2b: holdout RMSE with the full pipeline features, unweighted vs weighted

Setup:

- the `fit_predict_months` path is replicated with production features: target `mixed`, Huber
  α = 800, OOF group encodings, the LightGBM echo classifier and `_reconstruct_taxi`;
- train on 10 months, test on Jan + Jul 2025;
- weights apply to LIRF and LSZH training rows only, from the as-trained π, normalised to mean 1;
- the echo classifier is fitted once (best iteration 402) and shared by all variants, so only the
  regressor changes;
- LightGBM, η 0.05, at most 4000 rounds; 2064 s in total.

| variant | best_flip / best_direct | all | LIRF | LSZH |
|---|---|---|---|---|
| none | 3983 / 1069 | **336.15** | 654.46 | 209.73 |
| cap5 (= raw) | 4000 / 1115 | 336.21 | 653.93 | 209.94 |
| cap2.5 | 3994 / 1323 | 336.20 | 654.14 | 209.85 |

ΔRMSE vs unweighted, from a paired bootstrap over holdout rows (500 resamples, 95% CI):

| variant | all | LIRF | LSZH |
|---|---|---|---|
| cap5 | +0.05 [−0.12, 0.25] | −0.53 [−1.60, 0.42] | +0.21 [−0.51, 0.87] |
| cap2.5 | +0.05 [−0.14, 0.25] | −0.32 [−1.49, 0.93] | +0.12 [−0.29, 0.56] |

Unweighted airports move by 0.1–0.5 s between variants. That is the noise from a different tree
sequence, and it matches the size of the LIRF and LSZH changes.

**The "no gain" claim holds on real data.** Every CI covers 0, and the point estimate for the
combined set is slightly worse, as expected: weighting moves the regressor toward the true-taxi
target and away from the recorded one that the leaderboard scores. This matches the semi-synthetic
benchmark (−0.3 to +0.8 s on the leaderboard metric). It confirms the decision to submit unweighted.

## Caveats

- **Absolute RMSEs are not production numbers.** This is a single LightGBM with a faster learning
  rate and a round cap. The flip head hit the 4000-round cap in cap5, and came within 17 rounds of it
  in the other two variants. There is no CatBoost, no correctors and no blend, so only the
  differences between variants mean anything.
- The real data has no true-taxi ground truth on copied rows, so **the true-taxi gain cannot be
  measured here**. The semi-synthetic benchmark is the only evidence for it: −4 to −15 s on copied
  rows, with hole_pos recovering about 80% of the oracle gain.
- The weights for LIRF beyond 5 min, and for LSZH at 4 min, depend on the peer-shape assumption
  above. The as-trained LSZH weights also leave the +180 copy rows in place. That is consistent
  with how the production pipeline trains, but it understates the 2–3 min hole.
