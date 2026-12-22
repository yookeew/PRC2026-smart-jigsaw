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

## Next
1. Paper write-up: the EM as the plug-and-play method. Note what it found without being told: LIRF flip head, LSZH +180, LFPG takeoff − 4 s.
2. Optional: does the gain survive the production chain? (EM base in place of `lgb_mixed`, then the correctors.) The non-swap NM-unmatched gain (−84 s) may overlap with later stages.
3. Optional: LTFM is +51 min/day on the 2025 holdout day-level metric only (RMSE better, 2026 a tie). Check it.

## Gotchas
- Full runs are cached in `cache/swap_em/` (em_*.parquet, hand_rank.parquet, hand_holdout_ev.parquet). The `_fast` caches in `cache/swap_em/` predate the 2-head change (holdout_fast has the old schema). Don't mix them with full runs.
- Day-level metric: drop partial edge days (coverage below 97%), or LEBL/LFPG/LTFM blow up.
- Never commit, push or merge: the user does that.
