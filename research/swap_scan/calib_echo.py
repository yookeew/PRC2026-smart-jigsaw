"""Calibration of the production echo classifier across deciles of sched_to_takeoff.

Reads the production base model's holdout predictions (Jan + Jul 2025, classifier
trained on the other ten months; read-only):
    cache/eval/cat_mixed_f4m_holdout_ev.parquet
and reports, per airport and per decile of sched_takeoff_offset (= takeoff - SOBT),
the mean predicted P(echo) against the observed echo rate.

Two observed labels:
  echo   = |BLOCK - SCHED| < 30 s   (the classifier's own training label)
  copy180 = |BLOCK - SCHED - 180| <= 6 s  (the LSZH +3 min copy found by the swap scan;
            the classifier is never trained on it)

Usage: python research/swap_scan/calib_echo.py
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

EV = "cache/eval/cat_mixed_f4m_holdout_ev.parquet"
OUT = "research/swap_scan/out/calib"
AIRPORTS = ["LIRF", "LSZH"]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"


def deciles(ev: pl.DataFrame, apt: str) -> pl.DataFrame:
    g = ev.filter((pl.col("ADEP_mvt") == apt) & pl.col("d").is_not_null())
    off = g["sched_takeoff_offset"].to_numpy() / 60.0
    edges = np.unique(np.percentile(off, np.linspace(0, 100, 11)))
    k = np.clip(np.searchsorted(edges, off, "right") - 1, 0, len(edges) - 2)
    g = g.with_columns(pl.Series("dec", k + 1),
                       (pl.col("d").abs() < 30).alias("echo"),
                       ((pl.col("d") - 180).abs() <= 6).alias("copy180"))
    t = g.group_by("dec").agg(
        pl.len().alias("n"),
        pl.col("sched_takeoff_offset").min().truediv(60).alias("off_lo_min"),
        pl.col("sched_takeoff_offset").max().truediv(60).alias("off_hi_min"),
        pl.col("echo_prob").mean().alias("pred"),
        pl.col("echo").mean().alias("obs_echo"),
        pl.col("copy180").mean().alias("obs_copy180"),
    ).sort("dec").with_columns(
        (pl.col("obs_echo") - pl.col("pred")).alias("gap"),
        # binomial SE under the null "calibrated", i.e. at the predicted rate
        # (the observed rate's own SE is 0 in deciles with no echoes)
        (pl.col("pred") * (1 - pl.col("pred")) / pl.col("n")).sqrt().alias("se_obs"),
    ).with_columns((pl.col("gap") / pl.col("se_obs").clip(lower_bound=1e-9)).alias("z"))
    return t.with_columns(pl.lit(apt).alias("apt"))


def md(df: pl.DataFrame) -> str:
    fmt = {"off_lo_min": ".0f", "off_hi_min": ".0f", "pred": ".1%", "obs_echo": ".1%", "obs_copy180": ".1%",
           "gap": "+.1%", "se_obs": ".1%", "z": "+.1f"}
    cols = df.columns
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows(named=True):
        out.append("| " + " | ".join(format(r[c], fmt[c]) if c in fmt else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def plot(tabs: list[pl.DataFrame], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(tabs), figsize=(6.5 * len(tabs), 4), squeeze=False)
    for ax, t in zip(axes[0], tabs):
        x = t["dec"].to_numpy()
        ax.bar(x - 0.2, 100 * t["pred"].to_numpy(), width=0.4, color=BLUE, label="predicted P(echo)")
        ax.bar(x + 0.2, 100 * t["obs_echo"].to_numpy(), width=0.4, color=ORANGE, label="observed echo rate")
        ax.errorbar(x + 0.2, 100 * t["obs_echo"].to_numpy(), yerr=200 * t["se_obs"].to_numpy(), fmt="none",
                    ecolor=INK2, elinewidth=1, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a:.0f}..{b:.0f}" for a, b in zip(t["off_lo_min"], t["off_hi_min"])],
                           rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("decile of takeoff - SOBT (min)")
        ax.set_ylabel("% of departures")
        ax.set_title(f"{t['apt'][0]} holdout (Jan + Jul 2025), +-2 se", fontsize=10, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    ev = pl.read_parquet(EV)
    tabs = [deciles(ev, a) for a in AIRPORTS]
    pl.concat(tabs).write_csv(os.path.join(OUT, "calibration_deciles.csv"))
    plot(tabs, os.path.join(OUT, "calibration.png"))
    lines = ["# Echo classifier calibration by decile of sched_to_takeoff", "",
             f"Source: `{EV}` (production CatBoost base, holdout Jan + Jul 2025, out-of-sample P(echo)).", ""]
    for t in tabs:
        apt = t["apt"][0]
        tot_pred, tot_obs = (t["pred"] * t["n"]).sum() / t["n"].sum(), (t["obs_echo"] * t["n"]).sum() / t["n"].sum()
        lines += [f"## {apt}", "",
                  f"Overall: predicted {tot_pred:.2%}, observed {tot_obs:.2%}; max |z| over deciles "
                  f"{t['z'].abs().max():.1f}.", "",
                  md(t.select("dec", "n", "off_lo_min", "off_hi_min", "pred", "obs_echo", "gap", "se_obs", "z",
                              "obs_copy180")), ""]
    lines += ["![calibration](calibration.png)", ""]
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
