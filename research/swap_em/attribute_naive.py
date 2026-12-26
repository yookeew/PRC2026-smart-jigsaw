"""Why is EM's base regressor better than hand's at LIRF: label cleaning (r0 weights) or no echo encodings?

    python research/swap_em/attribute_naive.py

Three base regressors, all without any swap layer, all with the hand-built head choice (flip at LIRF, direct
elsewhere) and the hand-built caps ([0, 10800] s, [0, 140000] s at LIRF):
  hand base  clip(taxi_model_raw) from the cached lgb_mixed runs: echo encodings in, every row weight 1
  naive      run_naive.py: no echo encodings, every row weight 1
  EM clean   the EM's clean head: no echo encodings, swap rows down-weighted by r0
cleaning effect  = RMSE(EM clean) - RMSE(naive)
encodings effect = RMSE(naive) - RMSE(hand base)   (positive: the encodings help the hand base)
Bare bases are NOT a fair test of cleaning: EM clean is trained to ignore copied rows and relies on its swap
layer for them, so it loses on all-row RMSE without one. The verdict tables therefore put the SAME swap layer
on every base (both layers are copy stories, so this is exact):
  EM layer    (1 - p_swap) * base + p_swap * v      (v = EM's p_swap-weighted copy value, from em_*.parquet)
  hand layer  p_echo * clip(T - SCHED) + (1 - p_echo) * base
Seed check: naive seed 7 vs seed 42 on the holdout (feature_fraction draws change with the column count, so
the encodings contrast carries this much noise). Paired (airport, day) cluster bootstrap, as score.py.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decompose_hreg as D  # noqa: E402
from models.fit import CEIL, LIRF_RAW_CEIL  # noqa: E402

NV = D.C / "naive"
SPLITS = {"holdout": ("2025-01", "2025-07"), "2025-02": ("2025-02",), "2025-08": ("2025-08",), "2025-10": ("2025-10",)}


def hand_choice(df: pl.DataFrame, d: str, f: str) -> pl.Expr:
    lirf = pl.col("ADEP_mvt") == "LIRF"
    v = pl.when(lirf).then(pl.col(f)).otherwise(pl.col(d))
    return v.clip(0, pl.when(lirf).then(LIRF_RAW_CEIL).otherwise(CEIL))


def load() -> pl.DataFrame:
    e = D.load_monthout()
    parts = []
    for tag, months in SPLITS.items():
        p = NV / f"{tag}_s42.parquet"
        if not p.exists():
            print(f"missing {p.name}, split skipped")
            continue
        n = pl.read_parquet(p).select("MVT_ID_mvt", n_d="h_direct", n_f="h_flip", n_head="head")
        s7 = NV / f"{tag}_s7.parquet"
        if s7.exists():
            n = n.join(pl.read_parquet(s7).select("MVT_ID_mvt", n7_d="h_direct", n7_f="h_flip"), on="MVT_ID_mvt", how="left")
        em_head = pl.read_parquet(D.C / f"em_{tag}.parquet", columns=["MVT_ID_mvt", "head"])
        parts.append(n.join(em_head, on="MVT_ID_mvt", how="left").with_columns(split=pl.lit(tag)))
    n = pl.concat(parts, how="diagonal")
    e = e.join(n, on="MVT_ID_mvt", how="inner")
    lirf = pl.col("ADEP_mvt") == "LIRF"
    e = e.with_columns(naive=hand_choice(e, "n_d", "n_f"),
                       em_c=pl.col("em_clean").clip(0, pl.when(lirf).then(LIRF_RAW_CEIL).otherwise(CEIL)))
    if "n7_d" in e.columns:
        e = e.with_columns(naive7=hand_choice(e, "n7_d", "n7_f"))
    # the two swap layers, put on every base
    p, emc, emp = (e[c].to_numpy() for c in ("p_swap", "em_clean", "em"))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(p > 0, (emp - (1 - p) * emc) / p, 0.0)
    pe = e["echo_prob"].to_numpy()
    echo = np.clip(e["sched_takeoff_offset"].cast(pl.Float64).to_numpy(), 0, D.ECHO_WIDE_CEIL)
    bases = ["h_base", "naive", "em_c"] + (["naive7"] if "naive7" in e.columns else [])
    for b in bases:
        x = e[b].to_numpy()
        e = e.with_columns(pl.Series(f"{b}_L", (1 - p) * x + p * v), pl.Series(f"{b}_H", pe * echo + (1 - pe) * x))
    return e


def checks(e: pl.DataFrame):
    print("== checks\n")
    for tag in SPLITS:
        j = HERE / "out" / "naive" / f"{tag}_s42.json"
        if j.exists():
            ch = {r["airport"]: r["head"] for r in json.loads(j.read_text())["choice"]}
            print(f"  {tag}: naive's own head choice: " + ", ".join(f"{a}={h}" for a, h in sorted(ch.items()) if h != "direct")
                  + "  (all others direct)")
    em_heads = e.group_by("ADEP_mvt").agg(pl.col("head").unique()).filter(
        ((pl.col("ADEP_mvt") == "LIRF") & (pl.col("head").list.len() != 1)) |
        ((pl.col("ADEP_mvt") == "LIRF") & (pl.col("head").list.first() != "flip")) |
        ((pl.col("ADEP_mvt") != "LIRF") & (pl.col("head").list.contains("flip"))))
    print(f"  EM rows whose head differs from the hand choice: {'none' if em_heads.is_empty() else em_heads}")
    miss = e.filter((pl.col("ADEP_mvt") == "LIRF") & pl.col("sched_takeoff_offset").is_null()).height
    print(f"  LIRF rows with no SCHED (naive/EM flip falls back to direct; hand gives the flip value): {miss:,}")
    print(f"  rows by split: " + ", ".join(f"{s}={n:,}" for s, n in e.group_by("split").len().sort("split").iter_rows()))


def slices(e):
    lirf = pl.col("ADEP_mvt") == "LIRF"
    short = pl.col("taxi") <= D.TRIM
    return {"ALL": pl.lit(True), "ALL, labels <= 5 h": short, "LIRF": lirf, "LIRF, labels <= 5 h": lirf & short,
            "LIRF NM-matched": lirf & pl.col("aobt3_taxi").is_not_null(), "LSZH": pl.col("ADEP_mvt") == "LSZH"}


def table(e, title, sfx=""):
    hb, nv, ec = f"h_base{sfx}", f"naive{sfx}", f"em_c{sfx}"
    print(f"\n-- {title}")
    print(f"{'slice':22s} {'rows':>9s} {'hand base':>9s} {'naive':>8s} {'EM clean':>8s}   "
          f"{'cleaning: EM clean - naive':>30s}   {'encodings: naive - hand base':>30s}")
    for k, f in slices(e).items():
        s = e.filter(f)
        if not s.height:
            continue
        c = D.delta(s, ec, nv)
        x = D.delta(s, nv, hb)
        print(f"{k:22s} {s.height:9,} {D.rmse(s, hb):9.1f} {D.rmse(s, nv):8.1f} {D.rmse(s, ec):8.1f}   "
              f"{c[0]:+8.2f} [{c[1]:+7.2f}, {c[2]:+7.2f}]   {x[0]:+8.2f} [{x[1]:+7.2f}, {x[2]:+7.2f}]")


def seed_table(e, sfx="_L"):
    h = e.filter(pl.col("split") == "holdout")
    if "naive7" not in h.columns or h["naive7"].null_count() == h.height:
        return
    print(f"\n-- seed check, holdout, layer {sfx}: naive seed 7 vs seed 42, and the encodings contrast under each seed")
    print(f"{'slice':22s} {'s7 - s42':>26s}   {'naive42 - hand base':>26s}   {'naive7 - hand base':>26s}")
    for k, f in slices(h).items():
        s = h.filter(f)
        a, b, c = (D.delta(s, f"naive7{sfx}", f"naive{sfx}"), D.delta(s, f"naive{sfx}", f"h_base{sfx}"),
                   D.delta(s, f"naive7{sfx}", f"h_base{sfx}"))
        print(f"{k:22s} " + "   ".join(f"{z[0]:+7.2f} [{z[1]:+7.2f}, {z[2]:+7.2f}]" for z in (a, b, c)))


if __name__ == "__main__":
    e = load()
    checks(e)
    ns = e["split"].n_unique()
    print("\n== VERDICT: same EM swap layer on every base (hand base + EM layer, naive + EM layer, EM)")
    table(e, f"pooled over {ns} splits, EM layer", "_L")
    for s in SPLITS:
        if s in e["split"].unique().to_list():
            table(e.filter(pl.col("split") == s), f"{s}, EM layer", "_L")
    print("\n== robustness: same hand echo layer on every base")
    table(e, f"pooled over {ns} splits, hand layer", "_H")
    print("\n== bare bases, no layer (NOT a fair test of cleaning; for reference only)")
    table(e, f"pooled over {ns} splits, no layer")
    seed_table(e, "_L")
