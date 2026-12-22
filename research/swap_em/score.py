"""Algorithm 2 vs the hand-built pipeline, month by month, on identical rows.

    python research/swap_em/score.py [--suffix _fast]

hand  = cached production LightGBM (src/models/fit.py, target=mixed): hand-coded |d| < 30 s echo
        classifier on every airport, Rome on its own target, Rome-only ceiling, echo-rate inputs.
Rows: taxi >= 0, as in the hand-built pipeline's own reports. Uncertainty: paired bootstrap over
(airport, day) clusters, like tests/_harness.py.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from _harness import cluster_bootstrap  # noqa: E402

TRIM = 18000   # the project's trimmed score: labels up to 5 h


def load(suffix=""):
    hand = pl.concat([pl.read_parquet(f).select("MVT_ID_mvt", hand="pred", hand_p="echo_prob") for f in
                      [*sorted(glob.glob(str(ROOT / "cache/oof/lgb_mixed/*.parquet"))),
                       ROOT / "cache/eval/lgb_mixed_holdout_ev.parquet"]])
    P = ROOT / "cache/swap_em"
    files = [f for f in P.glob(f"em_*{suffix}.parquet")
             if ("_fast" in f.name) == ("_fast" in suffix) and "2026" not in f.name]
    em = pl.concat([pl.read_parquet(f).rename({"pred": "em"}) for f in files], how="diagonal")
    lab = pl.read_parquet(ROOT / "cache/features/labels2025.parquet")
    f = pl.read_parquet(ROOT / "cache/features/train2025.parquet", columns=["MVT_ID_mvt", "aobt3_taxi", "T"])
    e = (em.join(hand, on="MVT_ID_mvt").join(lab, on="MVT_ID_mvt").join(f, on="MVT_ID_mvt")
         .filter(pl.col("taxi") >= 0).with_columns(day=pl.col("T").dt.date()))
    nv = [x for x in P.glob(f"naive_*{suffix}.parquet") if ("_fast" in x.name) == ("_fast" in suffix)]
    if nv:
        e = e.join(pl.concat([pl.read_parquet(x).select("MVT_ID_mvt", naive="pred") for x in nv]), on="MVT_ID_mvt", how="left")
    return e


def rmse(c):
    return ((pl.col(c) - pl.col("taxi")) ** 2).mean().sqrt()


def delta(e, a="em", b="hand"):
    g = e.group_by("ADEP_mvt", "day").agg(((pl.col(a) - pl.col("taxi")) ** 2).sum().alias("sa"),
                                          ((pl.col(b) - pl.col("taxi")) ** 2).sum().alias("sb"), pl.len().alias("n"))
    return cluster_bootstrap(g["sb"].to_numpy(), g["sa"].to_numpy(), g["n"].to_numpy().astype(float))


def line(name, e):
    if not e.height:
        return
    n = f"{e.select(rmse('naive')).item():7.1f}" if "naive" in e.columns and e["naive"].null_count() == 0 else "      -"
    h, m = e.select(rmse("hand")).item(), e.select(rmse("em")).item()
    _, lo, hi, pw = delta(e)
    print(f"{name:26s} {e.height:9,} {n} {h:7.1f} {m:7.1f}  {m - h:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  P(worse) {pw:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    e = load(ap.parse_args().suffix)
    print(f"{'':26s} {'rows':>9} {'naive':>7} {'hand':>7} {'EM':>7}  EM-hand [95% CI]")
    sw = e.filter(pl.col("p_swap") > 0)["ADEP_mvt"].unique().sort().to_list()
    line("ALL", e)
    line("ALL, labels <= 5 h", e.filter(pl.col("taxi") <= TRIM))
    for a in sw:
        line(a, e.filter(pl.col("ADEP_mvt") == a))
        line(f"{a}, labels <= 5 h", e.filter((pl.col("ADEP_mvt") == a) & (pl.col("taxi") <= TRIM)))
    line("airports without swaps", e.filter(~pl.col("ADEP_mvt").is_in(sw)))
    for u in (False, True):
        line(f"  of which NM-{'un' if u else ''}matched", e.filter(~pl.col("ADEP_mvt").is_in(sw) & (pl.col("aobt3_taxi").is_null() == u)))
    for m in sorted(e["ym"].unique()):
        line(m, e.filter(pl.col("ym") == m))
        for a in sw:
            line(f"    {a}", e.filter((pl.col("ym") == m) & (pl.col("ADEP_mvt") == a)))
    for a in sorted(set(e["ADEP_mvt"]) - set(sw)):
        line(a, e.filter(pl.col("ADEP_mvt") == a))
    recon_table(e)


def recon_table(e):
    """Reconstruction head vs the score head on swap airports: mean shift (s) by P(swap) band.
    No truth exists on copied rows; this only shows where and how far the IPW weights move the estimate."""
    if "recon" not in e.columns or e["recon"].drop_nulls().drop_nans().len() == 0:
        return
    r = e.filter(pl.col("recon").is_not_nan()).with_columns(
        band=pl.col("p_swap").cut([0.1, 0.5], labels=["p<0.1", "0.1-0.5", ">0.5"]))
    print("\nreconstruction head minus score head (seconds of taxi)")
    print(r.group_by("ADEP_mvt", "band").agg(pl.len().alias("n"), (pl.col("recon") - pl.col("clean")).mean().round(1).alias("mean"),
                                             (pl.col("recon") - pl.col("clean")).abs().mean().round(1).alias("mean_abs"))
          .sort("ADEP_mvt", "band"))


if __name__ == "__main__":
    main()
