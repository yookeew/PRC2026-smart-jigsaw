# Swap EM vs the hand-built pipeline

## Preregistered gate (written 2026-12-21, before any full-size result)

**Question.** Can the generic EM, which knows only what the swap scanner found, replace the hand-built echo
handling without losing accuracy? A tie counts as success.

**Comparator.** The cached hand-built `lgb_mixed` base model (`cache/oof/lgb_mixed/`, `cache/eval/lgb_mixed_holdout_ev.parquet`;
2026 from `hand_2026.py`). It uses the same `cache/features/` and the same LightGBM settings. Its hand-made parts are:

- the mixed target, with LIRF hard-coded to flip;
- the |d| < 30 s echo classifier at all airports;
- the median prior for NM-unmatched rows;
- the echo-rate group encodings.

This is a base-model comparison, not a production-chain one.

**EM.** For each airport and swap the scanner flags in the training months:

- a gate classifier and the blend E[y|x] = Σ P(story|x) · value;
- soft labels inside the copy band only (the grey zone);
- an r0-weighted clean regressor for the score (no IPW);
- two clean heads (direct, flip), with each airport choosing its head on the early-stopping month;
- separately, an IPW-weighted reconstruction head (cap 5, positive delays only) that never enters the score.

**Tests.**

1. **Month-out.** The 10 OOF months plus the Jan + Jul holdout, rows with taxi ≥ 0, ΔRMSE = EM − hand, 95% CI
   from a bootstrap over (airport, day) clusters (`score.py`).
2. **2026 (Jan + Jul).** No labels exist. The metric is the RMS over airport-days of (implied Σ max(0, AOBT − SOBT)) − (EUROCONTROL
   published total), in minutes per day (`score_2026.py`). The same metric on the 2025 holdout gives its floor
   (the true labels score 69 min/day) and shows whether it ranks models the way RMSE does.

**PASS** if all of the following hold:

- (a) In test 1, EM is not significantly worse (CI lower bound ≤ 0) on ALL, on labels ≤ 5 h, on LIRF and on LSZH.
- (b) EM's ALL point estimate is ≤ +1.0 s.
- (c) In test 2, EM is not significantly worse on ALL.

Airports without swaps are reported only, because any gap there comes from the hand pipeline's extras, not from swap handling.

## Development notes

- The first fast run (direct head only): labels ≤ 5 h −2.4 s, but LIRF +180 s on full labels. The whole gap came from
  41 NM-unmatched LIRF rows with labels over 5 h and label ≈ T − SCHED. A taxi regressor cannot reach those values;
  hand's flip head can.
- Fix: both heads, each airport choosing on the early-stopping month. The choice reproduces the hand decision from
  data (flip at LIRF 888 vs 1018; direct at every other airport). Fast Aug 2025: LIRF went from +68 to −11.8 s.

## Results (full-size runs, 2026-12-22)

Full output: `out/score_monthout.txt` and `out/score_2026.txt`.

**Gate verdict: PASS. The EM doesn't just tie the hand pipeline; it beats it on every gated slice.**

### Test 1: month-out (12 months, 2.08M departures), ΔRMSE EM − hand in seconds

| slice | hand | EM | Δ [95% CI] |
|---|---|---|---|
| ALL | 273.7 | 269.7 | −3.92 [−5.78, −2.34] |
| labels ≤ 5 h | 241.3 | 237.7 | −3.58 [−4.82, −2.48] |
| LIRF | 564.5 | 552.4 | −12.07 [−21.79, −4.48] |
| LSZH | 297.0 | 296.1 | −0.99 [−2.40, −0.33] |
| LFPG (scanner: off-block = takeoff − 4 s, Feb fold only) | 326.4 | 323.2 | −3.18 [−6.33, −1.33] |
| airports without swaps, NM-matched | 197.2 | 197.2 | +0.02 [−0.22, +0.33] |
| airports without swaps, NM-unmatched | 725.4 | 641.1 | −84.3 [−116.2, −50.9] |

- **By month:** EM is better in 11 of 12 months, and Jul 2025 is a tie (−0.77 [−4.15, +2.23]).
- **By airport:** LIRF is a tie in Apr, Jul, Nov and Dec, and better in the other 8 months. LSZH is +1.0 in Nov (CI covers 0) and better or equal elsewhere.
- **Where the gain comes from:**
  - **Swap handling:** LIRF −12, LSZH −1.
  - **NM-unmatched rows elsewhere:** here hand falls back to a flat median prior, and EM's regressor does better. This gain is not swap-specific.
  - **NM-matched rows without swaps:** EM is identical to hand (+0.02), so its clean regressor is as good as hand's without the hand-made echo inputs.
- **Comparator freshness:** a refit of `lgb_mixed` on the current features (`hand_2026.py`) gives 335.69 on the holdout, against 335.63 for the cached version, so the comparison is not confounded.

### Test 2: day-level against EUROCONTROL published totals (RMS, minutes of delay per airport-day)

| | truth | hand | EM | Δ [95% CI] |
|---|---|---|---|---|
| 2025 holdout | 69.3 | 357.9 | 343.1 | −14.8 [−28.9, −2.1] |
| 2026 Jan + Jul | — | 559.2 | 498.7 | −60.4 [−83.7, −38.6] |

- **The metric agrees with RMSE on the holdout,** so it is a usable label-free check.
- **2026:** EM is better or tied at every airport. The largest gains are at LIRF (−141), EHAM (−143) and LEBL (−46).
- **The one significantly worse cell anywhere is LTFM on the 2025 holdout** (+51 [+18, +78]). On 2026 LTFM is a tie (−9), and LTFM's month-out RMSE is better (−7.0).
- **Size of the change:** the mean EM − hand per row in 2026 is within ±6 s everywhere except LIRF (−35 s, the swap airport).

### Reconstruction head (not scored)

The IPW head (cap 5) moves likely-copied rows (P(swap) > 0.5) by −7 s at LIRF and +2 s at LSZH. At P(swap) < 0.1 the mean shift is ≈ 0. There is no truth to score it against; the size matches Yuqi's benchmark (−4 to −15 s on copied rows).

### Reading

- The EM is a drop-in replacement for the hand echo logic at base-model level.
  - It needs no airport names and no hand-set offsets.
  - It rediscovers LIRF's flip target from data alone.
  - It handles the LSZH +180 s copy that hand never modelled, for −1 s. That matches Yuqi's ceiling of 2.35 s for perfect identification.
- **Not tested:** whether the gain survives the full production chain (CatBoost, correctors, day-level stages). The non-swap NM-unmatched gain may overlap with what later stages already fix.
