# Research progress (post-freeze)

Competition code is frozen. Research = the swap scanner and EM paper. Read this first each session.

## Split of work (from Yuqi's 2026-12-18 plan)
- **Yuqi:** real-data validation (~400 flights vs ADS-B and AOBT_3, precision/recall), then packaging the scanner. Email PRC about the Zurich 3-min and HSV 0-min snapping.
- **Partner (this branch `em`):** the EM, timeboxed to about one week from 2026-12-21. A tie with the hand pipeline counts as success.

## Done
- `research/swap_scan/`: scanner, BTS and PRC scans, IPW benchmark and real-data check (Yuqi). Findings: `prc_findings.md`, `ipw_findings.md`.
- `research/swap_em/`: EM (`em.py`), per-split runner (`run_dep.py`), resumable batch (`run_all.py`), month-out scorer (`score.py`), 2026 day-level scorer (`score_2026.py`), hand 2026 comparator (`hand_2026.py`). Unit tests pass.
- 2026-12-21: two clean heads with per-airport head choice, which fixes the LIRF long tail; IPW reconstruction head (`--recon`); 2026 refit on 12 months; the day-level 2026 metric (true labels score 69 min/day, models about 360). Gate preregistered in `research/swap_em/REPORT.md`.

## EM result (2026-12-22): gate PASS, details in `research/swap_em/REPORT.md`
- Month-out (12 months): EM − hand ALL −3.9 s [−5.8, −2.3]; LIRF −12.1; LSZH −1.0; non-swap NM-matched +0.02 (identical).
- 2026 day-level vs published totals: −60 min/day [−84, −39]; EM better or tied at every airport.
- The IPW reconstruction head moves copied LIRF rows by −7 s (no truth to score it).

## Gain decomposition (2026-12-26, Yuqi): over half of EM − hand is hand's stale median fallback
`research/swap_em/hand_posthoc.py` -> `out/hand_posthoc.txt`. Rebuilds hand variants from the cached components (no refit).
- `H_reg` = hand using its own regressor instead of the flat median on NM-unmatched rows. ALL 273.7 -> 271.4 (−2.3 s [−3.8, −1.1]). The regressor wins in all 12 months, holdout included; the fit.py note saying the median wins is out of date.
- Against `H_reg`, EM: ALL 269.7 vs 271.4 (−1.7 s, no CI yet); LIRF 552.4 vs 564.5; LSZH 296.1 vs 296.4; LFPG 323.2 vs 323.0 (all fallback); no-swap NM-unmatched 641 vs 627 (EM worse).
- Squared-error shares of the −3.9 s: fallback ~58%, the EM-specific remainder is all LIRF. Turning off the echo blend at clean airports and raising the ceiling to 140000: both ≈ 0.
- Gate still passes as preregistered. Post-hoc paper claim: ties hand-with-regressor everywhere, better at LIRF.
- **(Answered in the follow-up below.) Needs the per-row EM files (`cache/swap_em/`, Letong's machine):** (1) LIRF EM gain split by NM-matched/unmatched (59% of hand's LIRF squared error is in 1,488 unmatched rows); (2) paired CIs for EM vs `H_reg`; (3) `score_2026.py` with `H_reg` as the comparator (EHAM's −140 min/day, whose month-out unmatched rows go 388 -> 344 under `H_reg`).

### Follow-up with per-row EM files (2026-12-26): `research/swap_em/decompose_hreg.py` -> `out/decompose_hreg.txt`
- Month-out EM − H_reg: ALL −1.66 s [−3.61, −0.26]; labels ≤ 5 h −0.99 [−1.75, −0.17]. It is all LIRF: −12.1 [−21.7, −4.9] (≤ 5 h −8.6; NM-matched −5.0; the 1,488 NM-unmatched rows give 85% of the full-label squared-error gain). LSZH −0.3, LFPG +0.25, no-swap airports +0.44 (tie; LTFM +3.0 worse; EHAM/LEBL/LEMD −0.6 to −0.9).
- LIRF base vs swap layer: all swaps are copy stories, so each pipeline's layer can be put on the other's base exactly. EM's gate layer vs hand's echo blend on the same base is a tie (−5 to −7 s, CI covers 0; ≈ 0 on ≤ 5 h). On the same EM layer, EM's base beats hand's base: −6.8 [−9.4, −4.5], ≤ 5 h −9.5. So the LIRF gain comes from the EM-trained base regressor (r0-weighted labels, or no echo encodings: not yet separated), not from the prediction-time blend.
- Day-level: the EHAM 2026 gain is entirely the fallback (H_reg − hand −157; EM − H_reg +15). 2026 EM − H_reg −23 min/day [−38, −12]: LIRF −141, plus LEBL/LTFM/EGLL/LEMD, where EM runs 2–8 s shorter per row than H_reg; that's a bias shift, not swap handling.

### Bias and LTFM (2026-12-26): `research/swap_em/bias_ltfm.py` -> `out/bias_ltfm.txt`
- The day-level metric rewards shorter predictions: Σ max(0, T − SCHED − pred) is convex, so a model that predicts the mean undercounts delay (every model's mean error is negative: H_reg −116, EM −42 min/day on label-implied 2025 month-out).
- Hand's echo blend at airports with no swap adds +2 to +6 s of upward bias per row (NM-matched: H_reg vs plain regressor), with zero RMSE effect. Turning it off (`h_base`) reproduces EM's label-implied day-level gain at every no-swap airport except LTFM (RMS 368 vs EM 378 vs H_reg 376). So EM's day-level wins at no-swap airports = not modelling a swap the scanner didn't find. That's a real credit, but only visible on the day-level metric, not RMSE.
- LTFM (EM +3.0 s vs H_reg): 2025-02-19 and 2025-02-23 (mean taxi 46–49 min, 7× the usual NM-unmatched count) are 0.37e9 of the 0.44e9 squared-error loss. EM's base runs more negative at LTFM (−11.5 s vs −7.4 NM-matched) and under-predicts long taxis more (30–60 min +22 s, 1–2 h +97 s), while beating H_reg on the 10–20 min bulk (−5.3 s). The +51 min/day holdout day-level is the same bias overshooting (EM +74 vs truth).
- Those two days are a snow episode (LTFM METAR, `external-data/metar/`): snow 19–23 Feb, onset on the 19th with 25 kt gusts, 18 snow hours at −3 °C on the 23rd. Feb 2025 has 127 of LTFM's 143 snow hours in 2025, so the Feb fold trains on 16 snow hours (Mar/Apr/Dec): out of distribution for both models, worse for EM's shorter-running base. Footnote, not a model flaw. Jan 2026 has 74 LTFM snow hours; the 2026 refit does see Feb 2025.

### Cleaning vs encodings (2026-12-26): `research/swap_em/attribute_naive.py` -> `out/attribute_naive.txt`
Naive runs (`run_naive.py`, `run_naive_batch.sh`; holdout + 2025-02/08/10, holdout also seed 7) in `cache/swap_em/naive/`. Hand head choice and caps applied to every base, and the SAME swap layer on every base (bare bases are unfair to EM clean, which is trained to leave copied rows to the layer).
- **The LIRF base-model gain is label cleaning.** Cleaning (EM clean − naive, EM layer), pooled over 4 splits: LIRF −9.9 s [−14.2, −5.5], ≤ 5 h −11.9 [−16.3, −7.6], NM-matched −4.3 [−6.9, −1.7]. Negative in all 4 splits (Oct's CI covers 0). Under hand's echo layer: −8.5 / −10.5 / −3.5. LSZH −1.0 [−1.75, −0.37]; ALL −1.1.
- **The echo encodings add nothing once a swap layer is present:** naive − hand base = −0.3 [−0.95, +0.42] at LIRF, ≈ 0 everywhere. (They are worth ~7 s on bare bases, where they let the base absorb echo rows itself.)
- Seed noise (holdout, s7 vs s42): up to ~2 s at LIRF ≤ 5 h. ≪ the cleaning effect; the encodings effect sits inside it.
- More than half of LIRF's all-label cleaning gain sits in its ~770 NM-unmatched rows, but the NM-matched gain is significant on its own.

## Next
1. Paper write-up: the EM as the plug-and-play method. Note what it found without being told: LIRF flip head, LSZH +180, LFPG takeoff − 4 s.
2. Optional: does the gain survive the production chain? (EM base in place of `lgb_mixed`, then the correctors.) The non-swap NM-unmatched gain (−84 s) may overlap with later stages.
3. Optional: LTFM is +51 min/day on the 2025 holdout day-level metric only (RMSE better, 2026 a tie). Check it.

## Gotchas
- Full runs are cached in `cache/swap_em/` (em_*.parquet, hand_rank.parquet, hand_holdout_ev.parquet). The `_fast` caches in `cache/swap_em/` predate the 2-head change (holdout_fast has the old schema). Don't mix them with full runs.
- Day-level metric: drop partial edge days (coverage below 97%), or LEBL/LFPG/LTFM blow up.
- Never commit, push or merge: the user does that.
