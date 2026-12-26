"""Two refit-free checks on the EM vs H_reg comparison (decompose_hreg.py).

    python research/swap_em/bias_ltfm.py

1. Bias. EM runs 2-8 s shorter per row than H_reg on 2026 at the airports without swaps, and the day-level metric
   rewards that. Is EM also less biased where labels exist? Per airport on 2025 month-out: mean(pred - taxi), and
   the label-implied day-level error: sum max(0, (T - SCHED) - pred) - the same sum with the true label, per
   airport-day (no published totals, so no publication noise). Then the signed mean of the published-total error
   on the 2025 holdout for truth, H_reg and EM.
2. LTFM. EM is +3.0 s worse than H_reg month-out and +51 min/day on the holdout day-level. Where?
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decompose_hreg as D  # noqa: E402
import score_2026 as S26  # noqa: E402

ROOT = HERE.parents[1]
MODELS = ("hand", "H_reg", "em")


def part1(e: pl.DataFrame):
    print("== 1a. Per-row bias on 2025 month-out: mean(pred - taxi), s  (labels <= 5 h in brackets)\n")
    t = e.filter(pl.col("taxi") <= D.TRIM)
    rows = []
    for a in [*sorted(e["ADEP_mvt"].unique()), "ALL"]:
        s = e if a == "ALL" else e.filter(pl.col("ADEP_mvt") == a)
        st = t if a == "ALL" else t.filter(pl.col("ADEP_mvt") == a)
        rows.append([a] + [f"{(s[m] - s['taxi']).mean():+7.1f} [{(st[m] - st['taxi']).mean():+6.1f}]" for m in MODELS]
                    + [f"{(s['em'] - s['H_reg']).mean():+6.1f}"])
    print(f"{'airport':8s} " + " ".join(f"{m:>16s}" for m in MODELS) + f" {'EM-H_reg':>9s}")
    for r in rows:
        print(f"{r[0]:8s} " + " ".join(f"{x:>16s}" for x in r[1:4]) + f" {r[4]:>9s}")

    print("\n== 1b. Label-implied day-level error, 2025 month-out (minutes of delay per airport-day)")
    print("   err = sum max(0, (T - SCHED) - pred) - sum max(0, (T - SCHED) - taxi); rows with SCHED only\n")
    off = pl.col("sched_takeoff_offset").cast(pl.Float64)
    f = e.filter(off.is_not_null())
    g = f.group_by("ADEP_mvt", "day").agg(
        *[(((off - pl.col(m)).clip(0) - (off - pl.col("taxi")).clip(0)).sum() / 60).alias(m) for m in MODELS])
    print(f"{'airport':8s} {'days':>5s} " + " ".join(f"{m + ' mean':>11s} {m + ' RMS':>10s}" for m in MODELS))
    for a in [*sorted(g["ADEP_mvt"].unique()), "ALL"]:
        s = g if a == "ALL" else g.filter(pl.col("ADEP_mvt") == a)
        print(f"{a:8s} {s.height:5d} " + " ".join(f"{s[m].mean():+11.1f} {np.sqrt((s[m] ** 2).mean()):10.1f}" for m in MODELS))

    print("\n== 1c. Published-total day error on the 2025 holdout, signed mean (minutes per airport-day)")
    lab = pl.read_parquet(ROOT / "cache/features/labels2025.parquet").select("MVT_ID_mvt", "taxi")
    hev = D.add_hand(pl.read_parquet(ROOT / "cache/eval/lgb_mixed_holdout_ev.parquet")).select("MVT_ID_mvt", "hand", "H_reg")
    r25 = S26.raw(sorted((ROOT / "data/raw").glob("training_2025-0[17]-*.parquet")))
    ho = (r25.join(lab, on="MVT_ID_mvt").join(hev, on="MVT_ID_mvt")
          .join(pl.read_parquet(D.C / "em_holdout.parquet").select("MVT_ID_mvt", em="pred"), on="MVT_ID_mvt"))
    cols = {"truth": "taxi", "hand": "hand", "H_reg": "H_reg", "em": "em"}
    errs = None
    for m, c in cols.items():
        x = S26.day_err(ho, c, 2025).select("apt", "day", pl.col("err").alias(m))
        errs = x if errs is None else errs.join(x, on=["apt", "day"])
    print(f"{'airport':8s} {'days':>5s} " + " ".join(f"{m:>9s}" for m in cols) + "   (model - truth: H_reg, em)")
    for a in [*sorted(errs["apt"].unique()), "ALL"]:
        s = errs if a == "ALL" else errs.filter(pl.col("apt") == a)
        mu = {m: s[m].mean() for m in cols}
        print(f"{a:8s} {s.height:5d} " + " ".join(f"{mu[m]:+9.1f}" for m in cols)
              + f"   {mu['H_reg'] - mu['truth']:+8.1f} {mu['em'] - mu['truth']:+8.1f}")


def part2(e: pl.DataFrame):
    print("\n== 2. LTFM: EM vs H_reg\n")
    l = e.filter(pl.col("ADEP_mvt") == "LTFM").with_columns(
        um=pl.col("aobt3_taxi").is_null(),
        bin=pl.col("taxi").cut([600, 1200, 1800, 3600, 7200], labels=["<10m", "10-20m", "20-30m", "30-60m", "1-2h", ">2h"]))
    print(f"{'slice':22s} {'rows':>8s} {'hand':>7s} {'H_reg':>7s} {'EM':>7s}  EM-H_reg [95% CI]   SSE gain EM vs H_reg (share)")
    tot = float(((l["H_reg"] - l["taxi"]) ** 2).sum() - ((l["em"] - l["taxi"]) ** 2).sum())

    def ln(name, s):
        if not s.height:
            return
        pt, lo, hi, _ = D.delta(s, "em", "H_reg")
        g = float(((s["H_reg"] - s["taxi"]) ** 2).sum() - ((s["em"] - s["taxi"]) ** 2).sum())
        print(f"{name:22s} {s.height:8,} " + " ".join(f"{D.rmse(s, m):7.1f}" for m in MODELS)
              + f"  {pt:+7.2f} [{lo:+7.2f}, {hi:+7.2f}]   {g / 1e9:+6.2f}e9 ({g / tot:+.0%})")

    ln("LTFM", l)
    ln("  NM-matched", l.filter(~pl.col("um")))
    ln("  NM-unmatched", l.filter(pl.col("um")))
    for b in l["bin"].cat.get_categories():
        ln(f"  label {b}", l.filter(pl.col("bin") == b))
    for m in sorted(l["ym"].unique()):
        ln(f"  {m}", l.filter(pl.col("ym") == m))
    print("\n  mean(pred - taxi) by label bin, s")
    print(l.group_by("bin").agg(pl.len().alias("n"), *[(pl.col(m) - pl.col("taxi")).mean().round(1).alias(m) for m in MODELS])
          .sort("bin"))
    print("\n  hand's echo blend at LTFM: mean echo_prob, and RMSE of H_reg with the blend off (plain regressor)")
    print(f"  mean echo_prob {l['echo_prob'].mean():.4f}   rows with echo_prob > 0.5: {(l['echo_prob'] > 0.5).sum():,}"
          f"   H_reg {D.rmse(l, 'H_reg'):.1f}   plain regressor {D.rmse(l, 'h_base'):.1f}   EM {D.rmse(l, 'em'):.1f}")


if __name__ == "__main__":
    pl.Config.set_tbl_rows(20)
    e = D.load_monthout()
    part1(e)
    part2(e)
