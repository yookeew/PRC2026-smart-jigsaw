"""Where does EM's gain over the hand pipeline come from? Hand-side ablations, no refit.

    python research/swap_em/hand_posthoc.py

The cached hand predictions (cache/oof/lgb_mixed/ + cache/eval/lgb_mixed_holdout_ev.parquet) keep every
component of fit.py's _reconstruct_taxi: taxi_model_raw, echo_prob, use_prior. So hand variants that switch
off one hand-made part can be rebuilt exactly, without refitting:

  hand       as cached (rebuilt here and checked against the cached pred)
  H_reg      NM-unmatched rows use the regressor instead of the flat median prior
  H_noecho   no echo blend at the airports where the scanner found no swap (prior fallback kept)
  H_clean    both: at no-swap airports, the plain clipped regressor
  H_clean_c  H_clean with the 140000 s ceiling (EM's) instead of 3 h at no-swap airports

What a refit-free ablation cannot switch off: the echo-rate / mean-d encodings (they are inside the
regressor). Rows and bootstrap match score.py: taxi >= 0, paired (airport, day) cluster bootstrap.
EM's own per-row predictions live only where the EM ran (cache/swap_em/); the EM column of the summary is
copied from out/score_monthout.txt.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))
from _harness import cluster_bootstrap  # noqa: E402
from models.fit import CEIL, ECHO_WIDE_CEIL, FLOOR, LIRF_RAW_CEIL  # noqa: E402

SWAP_APTS = ("LFPG", "LIRF", "LSZH")    # p_swap > 0 somewhere in score_monthout.txt
COLS = ["MVT_ID_mvt", "pred", "echo_prob", "taxi_model_raw", "use_prior"]
# EM RMSE per slice, from out/score_monthout.txt (same row filter)
EM = {"ALL": 269.7, "no-swap apts": 206.1, "  NM-matched": 197.2, "  NM-unmatched": 641.1,
      "LFPG": 323.2, "LIRF": 552.4, "LSZH": 296.1}


def load() -> pl.DataFrame:
    hand = pl.concat([pl.read_parquet(f, columns=COLS) for f in
                      [*sorted(glob.glob(str(ROOT / "cache/oof/lgb_mixed/*.parquet"))),
                       ROOT / "cache/eval/lgb_mixed_holdout_ev.parquet"]])
    lab = pl.read_parquet(ROOT / "cache/features/labels2025.parquet")
    f = pl.concat([pl.read_parquet(ROOT / "cache/features" / p, columns=["MVT_ID_mvt", "aobt3_taxi", "T", "sched_takeoff_offset"])
                   for p in ("train2025.parquet", "holdout_gap2025.parquet")]).unique("MVT_ID_mvt", keep="last")
    # holdout rows: the gap frame's values, as the hand holdout used (keep="last" picks holdout_gap2025)
    return (hand.join(lab, on="MVT_ID_mvt").join(f, on="MVT_ID_mvt")
            .filter(pl.col("taxi") >= 0).with_columns(day=pl.col("T").dt.date()))


def variants(e: pl.DataFrame) -> dict[str, np.ndarray]:
    off = e["sched_takeoff_offset"].cast(pl.Float64).to_numpy()
    raw = e["taxi_model_raw"].to_numpy()
    p = e["echo_prob"].to_numpy()
    up = e["use_prior"].to_numpy()
    lirf = (e["ADEP_mvt"] == "LIRF").to_numpy()
    clean_apt = ~e["ADEP_mvt"].is_in(SWAP_APTS).to_numpy()
    taxi_echo = np.clip(off, 0, ECHO_WIDE_CEIL)
    ceil = np.where(lirf, LIRF_RAW_CEIL, CEIL)
    model = np.clip(raw, FLOOR, ceil)
    # recover the prior on use_prior rows from the cached blend (exact wherever echo_prob < 1)
    pred = e["pred"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        prior = np.where(up & (p < 1 - 1e-9), (pred - p * taxi_echo) / (1 - p), 0.0)

    def recon(p_, up_, model_):
        return p_ * taxi_echo + (1 - p_) * np.where(up_, prior, model_)

    rebuilt = recon(p, up, model)
    err = np.nanmax(np.abs(rebuilt - pred))
    assert err < 1e-6, f"rebuild does not match cached pred (max abs diff {err})"
    p0 = np.where(clean_apt, 0.0, p)
    no_up = np.zeros_like(up)
    model_c = np.where(clean_apt, np.clip(raw, FLOOR, ECHO_WIDE_CEIL), model)
    return {"hand": pred,
            "H_reg": recon(p, no_up, model),
            "H_noecho": recon(p0, up, model),
            "H_clean": recon(p0, no_up, model),
            "H_clean_c": recon(p0, no_up, model_c)}


def slices(e: pl.DataFrame) -> dict[str, np.ndarray]:
    apt = e["ADEP_mvt"].to_numpy()
    um = e["aobt3_taxi"].is_null().to_numpy()
    clean = ~np.isin(apt, SWAP_APTS)
    s = {"ALL": np.ones(len(apt), bool), "no-swap apts": clean,
         "  NM-matched": clean & ~um, "  NM-unmatched": clean & um}
    for a in SWAP_APTS:
        s[a] = apt == a
        s[f"  {a} NM-matched"] = (apt == a) & ~um
        s[f"  {a} NM-unmatched"] = (apt == a) & um
    for a in sorted(set(apt) - set(SWAP_APTS)):
        s[f"{a} NM-unmatched"] = (apt == a) & um
    return s


def boot(e, m, a, b):
    y = e["taxi"].to_numpy().astype(float)
    k = pl.DataFrame({"apt": e["ADEP_mvt"].to_numpy()[m], "day": e["day"].to_numpy()[m],
                      "sa": (a[m] - y[m]) ** 2, "sb": (b[m] - y[m]) ** 2})
    g = k.group_by("apt", "day").agg(pl.col("sa").sum(), pl.col("sb").sum(), pl.len().alias("n"))
    return cluster_bootstrap(g["sb"].to_numpy(), g["sa"].to_numpy(), g["n"].to_numpy().astype(float))


def em_sse_split():
    """Share of EM's squared-error gain over hand by slice, from the published per-slice RMSEs."""
    rows = {"LIRF": (160704, 564.5, 552.4), "LSZH": (134609, 297.0, 296.1), "LFPG": (239491, 326.4, 323.2),
            "no-swap NM-matched": (1534959, 197.2, 197.2), "no-swap NM-unmatched": (14915, 725.4, 641.1)}
    tot = 2084678 * (273.7 ** 2 - 269.7 ** 2)
    print("\nEM's squared-error gain over hand, by slice (from out/score_monthout.txt; RMSEs rounded to 0.1 s)")
    print(f"{'slice':24s} {'rows':>10} {'SSE gain':>10} {'share':>7}")
    for k, (n, h, m) in rows.items():
        g = n * (h ** 2 - m ** 2)
        print(f"{k:24s} {n:10,} {g / 1e9:9.2f}e9 {g / tot:7.1%}")
    print(f"{'ALL':24s} {2084678:10,} {tot / 1e9:9.2f}e9  (slices sum to {sum(n * (h*h - m*m) for n, h, m in rows.values()) / tot:.0%})")


if __name__ == "__main__":
    e = load()
    y_ = e["taxi"].to_numpy().astype(float)
    print(f"rows {e.height:,} (score.py ALL: 2,084,678)")
    V = variants(e)
    S = slices(e)
    names = list(V)
    print(f"\n{'slice':24s} {'rows':>9} " + " ".join(f"{n:>9s}" for n in names) + f" {'EM':>7s}")
    for s, m in S.items():
        r = [np.sqrt(np.mean((V[n][m] - y_[m]) ** 2)) for n in names]
        em = f"{EM[s]:7.1f}" if s in EM else "      -"
        print(f"{s:24s} {m.sum():9,} " + " ".join(f"{x:9.1f}" for x in r) + f" {em}")
    print("\nvariant - hand, RMSE delta in s [95% CI], paired (airport, day) cluster bootstrap")
    for s in ("ALL", "no-swap apts", "  NM-matched", "  NM-unmatched"):
        m = S[s]
        cells = []
        for n in names[1:]:
            pt, lo, hi, _ = boot(e, m, V[n], V["hand"])
            cells.append(f"{n} {pt:+7.2f} [{lo:+6.2f},{hi:+6.2f}]")
        print(f"{s:16s} " + "   ".join(cells))
    em_sse_split()
