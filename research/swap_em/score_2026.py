"""EM vs the hand-built pipeline where no labels exist: the 2026 months, against EUROCONTROL's published daily
all-causes pre-departure delay D = sum max(0, AOBT - SOBT) per airport x day (the day-level reconciliation's input).

    python research/swap_em/score_2026.py [_fast]

A prediction p implies AOBT = T - p, so each model implies a daily D_hat = sum max(0, (T - SCHED) - p) / 60 [min].
Error per airport-day = D_hat - D. Rows go to a day by their predicted off-block (pru_daily_recon.frame).
The 2025 holdout is scored the same way first, with the true labels as a third "model": it shows the floor of
the metric (publication noise) and whether the day-level ranking agrees with RMSE.
Used for evaluation only: nothing is fitted on the published totals here.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "post"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import pru_daily_recon as P  # noqa: E402
from _harness import cluster_bootstrap  # noqa: E402

C = ROOT / "cache" / "swap_em"
COVER = 0.97   # a day is scored only if we hold >= 97% of its published departures
COLS = ["MVT_ID_mvt", "ADEP_mvt", "FLIGHT_ID_mvt", "MVT_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt"]


def raw(paths):
    return pl.concat([pl.scan_parquet(p).filter(pl.col("PHASE_mvt") == "DEP").select(COLS) for p in paths]).collect()


def day_err(rows: pl.DataFrame, col: str, year: int) -> pl.DataFrame:
    f = P.frame(rows.with_columns(p=pl.col(col)), year).filter(pl.col("D").is_not_null() & pl.col("ts").is_not_null())
    return (f.group_by("apt", "day").agg(Dh=(pl.col("ts") - pl.col("p")).clip(0).sum() / 60, D=pl.col("D").first(),
                                         nD=pl.col("nD").first(), n=pl.len())
            .filter(pl.col("n") >= COVER * pl.col("nD"))      # drops the partial days at the window edges
            .with_columns(err=pl.col("Dh") - pl.col("D")))


def compare(rows, models: dict[str, str], year: int, ref: str, alt: str):
    errs = {m: day_err(rows, c, year).select("apt", "day", "n", pl.col("err").alias(m)) for m, c in models.items()}
    e = errs[ref]
    for m in models:
        if m != ref:
            e = e.join(errs[m].select("apt", "day", m), on=["apt", "day"])
    print(f"{'airport':8s} {'days':>5s} " + " ".join(f"{m + ' RMS':>10s}" for m in models) +
          f"   {alt}-{ref} [95% CI]   (minutes of delay per day)")
    for a in [*sorted(e["apt"].unique()), "ALL"]:
        s = e if a == "ALL" else e.filter(pl.col("apt") == a)
        rms = [float(np.sqrt((s[m] ** 2).mean())) for m in models]
        d, lo, hi, _ = cluster_bootstrap(s[ref].to_numpy() ** 2, s[alt].to_numpy() ** 2, np.ones(s.height))
        print(f"{a:8s} {s.height:5d} " + " ".join(f"{r:10.1f}" for r in rms) + f"   {d:+7.1f} [{lo:+7.1f}, {hi:+7.1f}]")


def main():
    sfx = sys.argv[1] if len(sys.argv) > 1 else ""      # e.g. _fast
    lab = pl.read_parquet(ROOT / "cache/features/labels2025.parquet").select("MVT_ID_mvt", "taxi")
    r25 = raw(sorted((ROOT / "data/raw").glob("training_2025-0[17]-*.parquet")))
    ho = (r25.join(lab, on="MVT_ID_mvt")
          .join(pl.read_parquet(ROOT / "cache/eval/lgb_mixed_holdout_ev.parquet").select("MVT_ID_mvt", hand="pred"), on="MVT_ID_mvt")
          .join(pl.read_parquet(C / f"em_holdout{sfx}.parquet").select("MVT_ID_mvt", em="pred"), on="MVT_ID_mvt"))
    print(f"== 2025 holdout (Jan + Jul), {ho.height:,} departures; 'truth' = the recorded labels\n")
    compare(ho, {"truth": "taxi", "hand": "hand", "em": "em"}, 2025, "hand", "em")

    need = [C / "hand_rank.parquet", C / f"em_2026{sfx}.parquet"]
    if not all(x.exists() for x in need):
        print("\n2026: skipped, missing", [x.name for x in need if not x.exists()])
        return
    r26 = raw([ROOT / "data/ranking/final_ranking.parquet"])
    rk = (r26.join(pl.read_parquet(C / "hand_rank.parquet").select("MVT_ID_mvt", hand="pred"), on="MVT_ID_mvt")
          .join(pl.read_parquet(C / f"em_2026{sfx}.parquet").select("MVT_ID_mvt", em="pred"), on="MVT_ID_mvt"))
    print(f"\n== 2026 (Jan + Jul), {rk.height:,} departures\n")
    compare(rk, {"hand": "hand", "em": "em"}, 2026, "hand", "em")
    d = rk.select(pl.col("ADEP_mvt"), diff=pl.col("em") - pl.col("hand"))
    print("\nEM - hand on 2026 rows (s):")
    print(d.group_by("ADEP_mvt").agg(pl.len().alias("n"), pl.col("diff").mean().round(1).alias("mean"),
                                     (pl.col("diff") ** 2).mean().sqrt().round(1).alias("rms")).sort("ADEP_mvt"))


if __name__ == "__main__":
    main()
