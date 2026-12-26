"""EM vs the hand pipeline with its own regressor fallback (H_reg), and where the remaining gain comes from.

    python research/swap_em/decompose_hreg.py

H_reg = hand with the flat median prior on NM-unmatched rows replaced by hand's own regressor
(hand_posthoc.py: refit-free, rebuilt from the cached components). It is the fair hand comparator, because the
median fallback was a stale hand choice that loses in every month.

1. Month-out: EM - H_reg, same rows and paired (airport, day) cluster bootstrap as score.py.
2. LIRF / LSZH: base model vs swap layer. Every flagged swap is a copy story (value T - ref - offset, not a
   function of the regressor), so EM's prediction is pred = (1 - p_swap) * clean + p_swap * v, with v
   recoverable per row, and each pipeline's swap layer can be put on the other's base model exactly:
       base  in {hand: clip(taxi_model_raw), EM: clean}
       layer in {none, hand: echo blend p_echo * clip(T - SCHED), EM: p_swap * v}
3. Day-level vs EUROCONTROL published totals (score_2026.py's metric), 2025 holdout and 2026, with H_reg.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import hand_posthoc as HP  # noqa: E402
import score_2026 as S26  # noqa: E402
from _harness import cluster_bootstrap  # noqa: E402  (on the path via hand_posthoc)
from models.fit import CEIL, ECHO_WIDE_CEIL, FLOOR, LIRF_RAW_CEIL  # noqa: E402

C = ROOT / "cache" / "swap_em"
TRIM = 18000
SWAP_APTS = HP.SWAP_APTS


# ------------------------------------------------------------------ data
def load_monthout() -> pl.DataFrame:
    e = HP.load()
    files = [f for f in C.glob("em_*.parquet") if "_fast" not in f.name and "2026" not in f.name]
    em = pl.concat([pl.read_parquet(f, columns=["MVT_ID_mvt", "pred", "clean", "p_swap"])
                    .rename({"pred": "em", "clean": "em_clean"}) for f in files])
    e = e.join(em, on="MVT_ID_mvt", how="inner")
    return add_hand(e)


def add_hand(e: pl.DataFrame) -> pl.DataFrame:
    """H_reg plus the base / layer pieces of both pipelines (columns added to e)."""
    V = HP.variants(e)
    off = e["sched_takeoff_offset"].cast(pl.Float64).to_numpy()
    lirf = (e["ADEP_mvt"] == "LIRF").to_numpy()
    p_echo = e["echo_prob"].to_numpy()
    h_base = np.clip(e["taxi_model_raw"].to_numpy(), FLOOR, np.where(lirf, LIRF_RAW_CEIL, CEIL))
    echo_val = np.clip(off, 0, ECHO_WIDE_CEIL)
    out = e.with_columns(hand=pl.Series(V["hand"]), H_reg=pl.Series(V["H_reg"]), h_base=pl.Series(h_base))
    if "em" not in e.columns:
        return out
    p = e["p_swap"].to_numpy()
    emc, emp = e["em_clean"].to_numpy(), e["em"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(p > 0, (emp - (1 - p) * emc) / p, 0.0)      # EM's p_swap-weighted copy value
    return out.with_columns(
        h_base_emlayer=pl.Series((1 - p) * h_base + p * v),          # hand base + EM swap layer
        em_base_hlayer=pl.Series(p_echo * echo_val + (1 - p_echo) * emc))  # EM base + hand echo layer


# ------------------------------------------------------------------ helpers
def rmse(e, c):
    return float(np.sqrt(((e[c] - e["taxi"]) ** 2).mean()))


def delta(e, a, b):
    """RMSE(a) - RMSE(b) with paired (airport, day) cluster bootstrap CI."""
    g = e.group_by("ADEP_mvt", "day").agg(((pl.col(a) - pl.col("taxi")) ** 2).sum().alias("sa"),
                                          ((pl.col(b) - pl.col("taxi")) ** 2).sum().alias("sb"), pl.len().alias("n"))
    return cluster_bootstrap(g["sb"].to_numpy(), g["sa"].to_numpy(), g["n"].to_numpy().astype(float))


def line(name, e, a="em", b="H_reg", extra=("hand",)):
    if not e.height:
        return
    pt, lo, hi, pw = delta(e, a, b)
    xs = " ".join(f"{rmse(e, c):7.1f}" for c in extra)
    print(f"{name:28s} {e.height:9,} {xs} {rmse(e, b):7.1f} {rmse(e, a):7.1f}  {pt:+7.2f} [{lo:+7.2f}, {hi:+7.2f}]  P(worse) {pw:.2f}")


def sse_share(e, a, b, masks):
    tot = float(((e[b] - e["taxi"]) ** 2).sum() - ((e[a] - e["taxi"]) ** 2).sum())
    print(f"\n  squared-error gain of {a} over {b}, by slice (total {tot / 1e9:+.2f}e9)")
    for k, m in masks.items():
        s = e.filter(m)
        g = float(((s[b] - s["taxi"]) ** 2).sum() - ((s[a] - s["taxi"]) ** 2).sum())
        print(f"    {k:30s} {s.height:9,} {g / 1e9:+7.2f}e9  {g / tot:+7.1%}")


# ------------------------------------------------------------------ 1. month-out
def part1(e):
    print("== 1. Month-out: EM vs H_reg (hand + its own regressor fallback)\n")
    print(f"{'slice':28s} {'rows':>9} {'hand':>7} {'H_reg':>7} {'EM':>7}  EM-H_reg [95% CI]")
    apt, um = pl.col("ADEP_mvt"), pl.col("aobt3_taxi").is_null()
    line("ALL", e)
    line("ALL, labels <= 5 h", e.filter(pl.col("taxi") <= TRIM))
    for a in SWAP_APTS:
        line(a, e.filter(apt == a))
        line(f"  {a} labels <= 5 h", e.filter((apt == a) & (pl.col("taxi") <= TRIM)))
        line(f"  {a} NM-matched", e.filter((apt == a) & ~um))
        line(f"  {a} NM-unmatched", e.filter((apt == a) & um))
    clean = ~apt.is_in(SWAP_APTS)
    line("airports without swaps", e.filter(clean))
    line("  NM-matched", e.filter(clean & ~um))
    line("  NM-unmatched", e.filter(clean & um))
    for a in sorted(set(e["ADEP_mvt"]) - set(SWAP_APTS)):
        line(a, e.filter(apt == a))
    print()
    for m in sorted(e["ym"].unique()):
        line(m, e.filter(pl.col("ym") == m))
        line("    LIRF", e.filter((pl.col("ym") == m) & (apt == "LIRF")))
    sse_share(e, "em", "H_reg", {
        "LIRF NM-matched": (apt == "LIRF") & ~um, "LIRF NM-unmatched": (apt == "LIRF") & um,
        "LSZH": apt == "LSZH", "LFPG": apt == "LFPG",
        "no-swap NM-matched": clean & ~um, "no-swap NM-unmatched": clean & um})


# ------------------------------------------------------------------ 2. base vs layer
CELLS = {"hand base, no layer": "h_base", "hand base + hand layer (=H_reg)": "H_reg",
         "hand base + EM layer": "h_base_emlayer", "EM base, no layer (EM clean)": "em_clean",
         "EM base + hand layer": "em_base_hlayer", "EM base + EM layer (=EM)": "em"}
CONTRASTS = [("base: EM clean - hand base (no layers)", "em_clean", "h_base"),
             ("hand layer gain on hand base", "H_reg", "h_base"),
             ("EM layer gain on hand base", "h_base_emlayer", "h_base"),
             ("hand layer gain on EM base", "em_base_hlayer", "em_clean"),
             ("EM layer gain on EM base", "em", "em_clean"),
             ("layer swap on hand base: EM layer - hand layer", "h_base_emlayer", "H_reg"),
             ("layer swap on EM base: EM layer - hand layer", "em", "em_base_hlayer"),
             ("base swap under EM layer: EM - hand base+EM layer", "em", "h_base_emlayer"),
             ("total: EM - H_reg", "em", "H_reg")]


def part2(e):
    print("\n== 2. Base model vs swap layer (copy stories only, so the cross cells are exact)")
    apt, um = pl.col("ADEP_mvt"), pl.col("aobt3_taxi").is_null()
    for a in ("LIRF", "LSZH"):
        for nm, f in (("all rows", apt == a), ("labels <= 5 h", (apt == a) & (pl.col("taxi") <= TRIM)),
                      ("NM-matched", (apt == a) & ~um), ("NM-unmatched", (apt == a) & um)):
            s = e.filter(f)
            print(f"\n-- {a}, {nm} ({s.height:,} rows)")
            for k, c in CELLS.items():
                print(f"   {k:36s} {rmse(s, c):8.1f}")
            if nm in ("all rows", "labels <= 5 h"):
                for k, x, y in CONTRASTS:
                    pt, lo, hi, _ = delta(s, x, y)
                    print(f"   {k:52s} {pt:+8.2f} [{lo:+7.2f}, {hi:+7.2f}]")


# ------------------------------------------------------------------ 3. day-level
def part3():
    print("\n== 3. Day-level vs EUROCONTROL published totals, with H_reg (RMS, minutes of delay per airport-day)")
    lab = pl.read_parquet(ROOT / "cache/features/labels2025.parquet").select("MVT_ID_mvt", "taxi")
    hev = pl.read_parquet(ROOT / "cache/eval/lgb_mixed_holdout_ev.parquet")
    hev = add_hand(hev).select("MVT_ID_mvt", "hand", "H_reg")
    r25 = S26.raw(sorted((ROOT / "data/raw").glob("training_2025-0[17]-*.parquet")))
    ho = (r25.join(lab, on="MVT_ID_mvt").join(hev, on="MVT_ID_mvt")
          .join(pl.read_parquet(C / "em_holdout.parquet").select("MVT_ID_mvt", em="pred"), on="MVT_ID_mvt"))
    print(f"\n-- 2025 holdout, {ho.height:,} departures: EM - H_reg")
    S26.compare(ho, {"truth": "taxi", "hand": "hand", "H_reg": "H_reg", "em": "em"}, 2025, "H_reg", "em")
    print(f"\n-- 2025 holdout: H_reg - hand")
    S26.compare(ho, {"hand": "hand", "H_reg": "H_reg"}, 2025, "hand", "H_reg")

    hr = pl.read_parquet(C / "hand_rank.parquet")
    feats = pl.read_parquet(ROOT / "cache/features/ranking.parquet", columns=["MVT_ID_mvt", "ADEP_mvt", "sched_takeoff_offset"])
    hr = add_hand(hr.join(feats, on="MVT_ID_mvt")).select("MVT_ID_mvt", "hand", "H_reg")
    r26 = S26.raw([ROOT / "data/ranking/final_ranking.parquet"])
    rk = (r26.join(hr, on="MVT_ID_mvt")
          .join(pl.read_parquet(C / "em_2026.parquet").select("MVT_ID_mvt", em="pred"), on="MVT_ID_mvt"))
    print(f"\n-- 2026, {rk.height:,} departures: EM - H_reg")
    S26.compare(rk, {"hand": "hand", "H_reg": "H_reg", "em": "em"}, 2026, "H_reg", "em")
    print(f"\n-- 2026: H_reg - hand")
    S26.compare(rk, {"hand": "hand", "H_reg": "H_reg"}, 2026, "hand", "H_reg")
    print("\nper-row mean shift on 2026 (s of taxi): H_reg - hand, EM - H_reg")
    print(rk.group_by("ADEP_mvt").agg(pl.len().alias("n"),
                                      (pl.col("H_reg") - pl.col("hand")).mean().round(1).alias("Hreg-hand"),
                                      (pl.col("em") - pl.col("H_reg")).mean().round(1).alias("EM-Hreg"),
                                      (pl.col("em") - pl.col("H_reg")).pow(2).mean().sqrt().round(1).alias("rms EM-Hreg"))
          .sort("ADEP_mvt"))


if __name__ == "__main__":
    pl.Config.set_tbl_rows(20)
    e = load_monthout()
    print(f"month-out rows {e.height:,} (score.py ALL: 2,084,678)\n")
    part1(e)
    part2(e)
    part3()
