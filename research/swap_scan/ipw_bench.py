"""Semi-synthetic benchmark: delay-dependent copying and inverse-probability weights.

Question: when the chance that off-block is overwritten by the schedule depends on
the TRUE pushback delay (HSV, LIRF, LSZH all show this), the uncopied rows are a
selected sample, short of small delays. Does weighting the regressor by
1 / (1 - pi(d)) fix that, and what does it do to the leaderboard metric?

Real 2025 departures from airports where the swap scan found no copy (EDDF, EGLL,
LEMD) are the truth. Copies are planted with a known pi(true delay):
  flat : 15% everywhere                          (control: weights should do nothing)
  rome : 8% + 55% on small positive delays       (~60% at +1 min, as at LIRF)
  hsv  : 92% on small positive delays, 0 beyond  (as at HSV)
A copied row records BLOCK = SCHED, so its recorded taxi = takeoff - SCHED.

Pipeline mimicked (simplified, not the production feature set):
  echo rule      : |recorded BLOCK - SCHED| < 30 s  (same rule as fit_echo_classifier)
  classifier     : LightGBM P(echo | x)
  regressor      : LightGBM taxi on non-echo training rows, optionally weighted
  leaderboard    : y_hat = P(echo|x) * (T - SCHED) + (1 - P(echo|x)) * taxi_hat
Weights 1 / (1 - pi(d_obs)) on the uncopied rows, where d_obs is observed. pi is
either the planted one (oracle) or estimated from the hole: the airport's own
uncopied delay histogram against the other airports' shape scaled to its own
8..40 min level (the same peer-shape assumption as the HSV before/after).
pi is estimated on training months only.

Holdout = Jan + Jul 2025; train = the other ten months.

Usage: python research/swap_scan/ipw_bench.py [--raw data/raw] [--seeds 2]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

AIRPORTS = ["EDDF", "EGLL", "LEMD"]
TEST_MONTHS = (1, 7)
ECHO_S = 30
SCENARIOS = {
    "flat": dict(base=0.15, amp=0.00, d50=4.5, s=0.8),
    "rome": dict(base=0.08, amp=0.55, d50=4.5, s=0.8),
    "hsv": dict(base=0.00, amp=0.92, d50=4.5, s=0.8),
}
CAT = ["operator", "actype", "wake", "stand", "runway", "segment"]
NUM = ["S", "hour", "dow", "n_dep", "n_arr"]
FEATSETS = {"base": NUM + CAT, "with_aobt3": NUM + CAT + ["aobt3_d"]}
PI_LO, PI_HI = -10, 15      # minutes where the hole estimator may put copying
TAIL = (8, 40)              # minutes assumed untouched; anchors each airport's level
LGB = dict(objective="regression", learning_rate=0.1, num_leaves=63, min_data_in_leaf=100,
           feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, max_bin=127,
           deterministic=True, force_row_wise=True, num_threads=8, verbose=-1, seed=42)
ROUNDS = 300


# ---------------------------------------------------------------------------
def pi_profile(d_min: np.ndarray, base: float, amp: float, d50: float, s: float) -> np.ndarray:
    """Planted copy probability as a function of the true delay in minutes."""
    bump = amp / (1.0 + np.exp((d_min - d50) / s))
    return np.clip(base + np.where(d_min > 0, bump, 0.0), 0, 0.99)


def load(raw: str) -> dict[str, pl.DataFrame]:
    files = sorted(glob.glob(os.path.join(raw, "*.parquet")))
    lf = pl.scan_parquet(files)
    e = lambda c: pl.col(c).dt.epoch("s")  # noqa: E731
    arr = (lf.filter((pl.col("PHASE_mvt") == "ARR") & pl.col("ADES_mvt").is_in(AIRPORTS))
           .select(pl.col("ADES_mvt").alias("apt"), e("MVT_TIME_UTC_mvt").alias("T")).collect())
    dep = (lf.filter((pl.col("PHASE_mvt") == "DEP") & pl.col("ADEP_mvt").is_in(AIRPORTS))
           .select(pl.col("ADEP_mvt").alias("apt"), e("MVT_TIME_UTC_mvt").alias("T"),
                   e("BLOCK_TIME_UTC_mvt").alias("B"), e("SCHED_TIME_UTC_mvt").alias("SOBT"),
                   e("AOBT_3_flt").alias("AOBT3"),
                   pl.col("AIRCRAFT_OPERATOR_flt").alias("operator"),
                   pl.col("AIRCRAFT_TYPE_mvt").alias("actype"), pl.col("WK_TBL_CAT_flt").alias("wake"),
                   pl.col("STAND_mvt").alias("stand"), pl.col("RUNWAY_mvt").alias("runway"),
                   pl.col("MARKET_SEGMENT_flt").alias("segment"),
                   pl.col("MVT_TIME_UTC_mvt").dt.month().alias("month"),
                   pl.col("MVT_TIME_UTC_mvt").dt.hour().alias("hour"),
                   pl.col("MVT_TIME_UTC_mvt").dt.weekday().alias("dow"))
           .collect())
    out = {}
    for apt in AIRPORTS:
        d = dep.filter(pl.col("apt") == apt).sort("T")
        T = d["T"].to_numpy()
        n_dep = np.searchsorted(T, T + 600, "right") - np.searchsorted(T, T - 600, "left") - 1
        Ta = np.sort(arr.filter(pl.col("apt") == apt)["T"].to_numpy())
        n_arr = np.searchsorted(Ta, T + 600, "right") - np.searchsorted(Ta, T - 600, "left")
        d = d.with_columns(
            pl.Series("n_dep", n_dep), pl.Series("n_arr", n_arr),
            (pl.col("T") - pl.col("B")).alias("taxi_true"),
            (pl.col("B") - pl.col("SOBT")).alias("d_true"),
            (pl.col("T") - pl.col("SOBT")).alias("S"),
            (pl.col("AOBT3") - pl.col("SOBT")).alias("aobt3_d"),
        ).filter(pl.col("taxi_true").is_between(60, 7200) & pl.col("d_true").is_between(-3600, 6 * 3600))
        out[apt] = d
    return out


# ---------------------------------------------------------------------------
def delay_hist(d_s: np.ndarray, lo=PI_LO, hi=TAIL[1]) -> tuple[np.ndarray, np.ndarray]:
    """1-minute histogram of delays over [lo, hi) minutes (rows inside the echo rule excluded)."""
    edges = np.arange(lo, hi + 1)
    h, _ = np.histogram(d_s / 60.0, bins=edges)
    return h.astype(float), edges


def estimate_pi(own_d_s: np.ndarray, peer_d_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hole estimator: pi_hat per 1-min bin over [PI_LO, PI_HI) from own uncopied delays
    against the peers' shape, scaled on TAIL. Only the delay-DEPENDENT part is
    identified: a flat copy rate depletes the tail too and is absorbed by the
    scaling, which is fine because a constant weight does not change the fit."""
    ho, edges = delay_hist(own_d_s)
    hp, _ = delay_hist(peer_d_s)
    t = (edges[:-1] >= TAIL[0]) & (edges[:-1] < TAIL[1])
    exp = hp * ho[t].sum() / max(hp[t].sum(), 1.0)
    kept = ho / np.maximum(exp, 1e-9)
    pi = np.clip(1.0 - kept, 0.0, 0.95)
    pi[edges[:-1] >= PI_HI] = 0.0
    pi[(edges[:-1] > -1) & (edges[:-1] < 0)] = 0.0  # the [-1, 0) bin is cut by the echo rule
    pi[edges[:-1] == 0] = 0.0                       # so is [0, 1); left to the flat part
    return pi, edges


def pi_lookup(pi: np.ndarray, edges: np.ndarray, d_s: np.ndarray) -> np.ndarray:
    k = np.floor(d_s / 60.0).astype(int) - int(edges[0])
    ok = (k >= 0) & (k < pi.size)
    out = np.zeros(d_s.size)
    out[ok] = pi[k[ok]]
    return out


# ---------------------------------------------------------------------------
def to_pandas(df: pl.DataFrame, feats: list[str], cats_ref: dict) -> pd.DataFrame:
    pdf = df.select(feats).to_pandas()
    for c in feats:
        if c in CAT:
            pdf[c] = pd.Categorical(pdf[c], categories=cats_ref[c])
    return pdf


def fit_predict(X_tr, y_tr, X_te, w=None, binary=False):
    import lightgbm as lgb
    params = dict(LGB, objective="binary") if binary else LGB
    ds = lgb.Dataset(X_tr, y_tr, weight=w, categorical_feature=[c for c in X_tr.columns if c in CAT])
    m = lgb.train(params, ds, num_boost_round=ROUNDS)
    return m.predict(X_te)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def kish_ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum()) / w.size


BINS = [(-1e9, 0, "<=0"), (0, 3, "0-3"), (3, 7, "3-7"), (7, 15, "7-15"), (15, 1e9, ">15")]


def run(data: dict[str, pl.DataFrame], seeds: int, out_dir: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows, curves = [], []
    for apt in AIRPORTS:
        base = data[apt]
        peers = np.concatenate([data[p].filter(~pl.col("month").is_in(TEST_MONTHS)
                                               & (pl.col("d_true").abs() >= ECHO_S))["d_true"].to_numpy()
                                for p in AIRPORTS if p != apt])
        cats_ref = {c: base[c].drop_nulls().unique().sort().to_list() for c in CAT}
        for scen, par in SCENARIOS.items():
            for seed in range(seeds):
                rng = np.random.default_rng(1000 * seed + list(SCENARIOS).index(scen))
                d_true = base["d_true"].to_numpy()
                pi_true = pi_profile(d_true / 60.0, **par)
                copied = rng.random(d_true.size) < pi_true
                df = base.with_columns(
                    pl.Series("copied", copied),
                    pl.Series("pi_true", pi_true),
                    pl.when(pl.Series(copied)).then(pl.col("S")).otherwise(pl.col("taxi_true")).alias("taxi_rec"),
                    pl.when(pl.Series(copied)).then(0).otherwise(pl.col("d_true")).alias("d_rec"),
                ).with_columns((pl.col("d_rec").abs() < ECHO_S).alias("echo"))
                tr = df.filter(~pl.col("month").is_in(TEST_MONTHS))
                te = df.filter(pl.col("month").is_in(TEST_MONTHS))
                reg_tr = tr.filter(~pl.col("echo"))

                # pi: oracle and hole-estimated (training months only)
                pi_hat, edges = estimate_pi(reg_tr["d_rec"].to_numpy(), peers)
                if seed == 0:
                    mid = edges[:-1] + 0.5
                    for m_, ph in zip(mid, pi_hat):
                        if PI_LO <= m_ < PI_HI:
                            curves.append({"apt": apt, "scenario": scen, "minute": float(m_), "pi_hat": float(ph),
                                           "pi_true": float(pi_profile(np.array([m_]), **par)[0])})
                d_obs = reg_tr["d_rec"].to_numpy()
                # hole_pos: same estimate, restricted to positive delays (the HSV / LIRF / LSZH
                # pattern: copying absorbs late pushbacks); protects against peer-shape
                # mismatch on the early side, where airports differ a lot
                pi_pos = np.where(edges[:-1] >= 0, pi_hat, 0.0)
                pis = {"oracle": reg_tr["pi_true"].to_numpy(), "hole": pi_lookup(pi_hat, edges, d_obs),
                       "hole_pos": pi_lookup(pi_pos, edges, d_obs)}
                # only the delay-dependent part matters for the fit; remove the flat floor
                pis["oracle"] = np.clip((pis["oracle"] - par["base"]) / (1 - par["base"]), 0, 0.99)
                variants = {"none": None}
                for src in ("oracle", "hole", "hole_pos"):
                    w = 1.0 / (1.0 - pis[src])
                    for cap in (None, 5.0, 2.5):
                        wc = w if cap is None else np.minimum(w, cap)
                        variants[f"{src}" + ("" if cap is None else f"_cap{cap:g}")] = wc / wc.mean()

                for fs, feats in FEATSETS.items():
                    t0 = time.time()
                    X_tr_all = to_pandas(tr, feats, cats_ref)
                    X_te = to_pandas(te, feats, cats_ref)
                    p_echo = fit_predict(X_tr_all, tr["echo"].to_numpy().astype(float), X_te, binary=True)
                    X_reg = to_pandas(reg_tr, feats, cats_ref)
                    y_reg = reg_tr["taxi_rec"].to_numpy().astype(float)
                    S_te = te["S"].to_numpy().astype(float)
                    y_rec = te["taxi_rec"].to_numpy().astype(float)
                    y_true = te["taxi_true"].to_numpy().astype(float)
                    dt_te = te["d_true"].to_numpy() / 60.0
                    cp_te = te["copied"].to_numpy()
                    for vname, w in variants.items():
                        taxi_hat = fit_predict(X_reg, y_reg, X_te, w=w)
                        y_hat = p_echo * S_te + (1 - p_echo) * taxi_hat
                        r = {"apt": apt, "scenario": scen, "seed": seed, "features": fs, "weights": vname,
                             "copied_share": float(copied.mean()),
                             "w_max": float(w.max()) if w is not None else 1.0,
                             "w_ess": kish_ess(w) if w is not None else 1.0,
                             "capped_share": float((w >= w.max() - 1e-9).mean()) if (w is not None and "cap" in vname) else 0.0,
                             "rmse_recorded": rmse(y_hat, y_rec),
                             "rmse_true_all": rmse(taxi_hat, y_true),
                             "rmse_true_copied": rmse(taxi_hat[cp_te], y_true[cp_te]) if cp_te.any() else np.nan,
                             "bias_true_all": float(np.mean(taxi_hat - y_true)),
                             "bias_true_copied": float(np.mean(taxi_hat[cp_te] - y_true[cp_te])) if cp_te.any() else np.nan}
                        for lo, hi, lab in BINS:
                            sel = (dt_te > lo) & (dt_te <= hi)
                            r[f"bias_true_d{lab}"] = float(np.mean(taxi_hat[sel] - y_true[sel])) if sel.any() else np.nan
                        rows.append(r)
                    print(f"{apt} {scen} seed{seed} {fs}: {len(variants)} regressors in {time.time() - t0:.0f}s",
                          flush=True)
                pl.DataFrame(rows).write_csv(os.path.join(out_dir, "results.csv"))
    return pl.DataFrame(rows), pl.DataFrame(curves)


# ---------------------------------------------------------------------------
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"


def plot_curves(curves: pl.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scen = list(SCENARIOS)
    fig, axes = plt.subplots(len(AIRPORTS), len(scen), figsize=(13, 3.2 * len(AIRPORTS)), sharex=True, sharey=True)
    for i, apt in enumerate(AIRPORTS):
        for j, s in enumerate(scen):
            ax = axes[i, j]
            c = curves.filter((pl.col("apt") == apt) & (pl.col("scenario") == s)).sort("minute")
            base = SCENARIOS[s]["base"]
            ax.plot(c["minute"], (c["pi_true"] - base) / (1 - base), color=INK2, lw=2, ls="--",
                    label="planted (delay-dependent part)")
            ax.bar(c["minute"], c["pi_hat"], width=0.8, color=BLUE, label="estimated from the hole")
            ax.set_title(f"{apt} / {s}", fontsize=10, color=INK, loc="left")
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == len(AIRPORTS) - 1:
                ax.set_xlabel("true pushback delay (min)")
            if j == 0:
                ax.set_ylabel("copy probability")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def md_table(df: pl.DataFrame, fmt: str = ".1f") -> str:
    cols = df.columns
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows():
        out.append("| " + " | ".join(format(v, fmt) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def report(res: pl.DataFrame, out_dir: str) -> None:
    keys = ["scenario", "features", "weights"]
    agg = res.group_by(keys).agg(
        pl.col("copied_share").mean(), pl.col("w_max").mean(), pl.col("w_ess").mean(),
        pl.col("rmse_recorded").mean(), pl.col("rmse_true_all").mean(), pl.col("rmse_true_copied").mean(),
        pl.col("bias_true_all").mean(), pl.col("bias_true_copied").mean(),
        *[pl.col(f"bias_true_d{lab}").mean() for _, _, lab in BINS])
    none = agg.filter(pl.col("weights") == "none").select(
        "scenario", "features", pl.col("rmse_recorded").alias("rec0"), pl.col("rmse_true_all").alias("true0"),
        pl.col("rmse_true_copied").alias("cop0"))
    agg = agg.join(none, on=["scenario", "features"]).with_columns(
        (pl.col("rmse_recorded") - pl.col("rec0")).alias("d_rmse_recorded"),
        (pl.col("rmse_true_all") - pl.col("true0")).alias("d_rmse_true_all"),
        (pl.col("rmse_true_copied") - pl.col("cop0")).alias("d_rmse_true_copied"),
    ).sort("scenario", "features", "weights")
    agg.write_csv(os.path.join(out_dir, "summary.csv"))
    order = {"flat": 0, "rome": 1, "hsv": 2}
    agg = agg.with_columns(pl.col("scenario").replace_strict(order).alias("_o")).sort("_o", "features", "weights")
    t1 = agg.select("scenario", "features", "weights", "w_max", "w_ess", "rmse_recorded", "d_rmse_recorded",
                    "rmse_true_all", "d_rmse_true_all", "rmse_true_copied", "d_rmse_true_copied")
    t2 = agg.select("scenario", "features", "weights", "bias_true_all", "bias_true_copied",
                    *[f"bias_true_d{lab}" for _, _, lab in BINS])
    ref = agg.filter((pl.col("scenario") == "flat") & (pl.col("weights") == "none")).select(
        "features", *[pl.col(f"bias_true_d{lab}").alias(f"ref_{lab}") for _, _, lab in BINS])
    t3 = agg.join(ref, on="features").select(
        "scenario", "features", "weights",
        *[(pl.col(f"bias_true_d{lab}") - pl.col(f"ref_{lab}")).alias(f"sel_bias_d{lab}") for _, _, lab in BINS])
    n_runs = res.select("apt", "seed").unique().height
    fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ipw_findings.md")
    findings = open(fp, encoding="utf-8").read().strip().splitlines() if os.path.exists(fp) else []
    txt = [
        "# Delay-dependent copying: inverse-probability-weights benchmark", "",
        *findings, "",
        "## Setup", "",
        (__doc__ or "").strip(), "",
        f"Means over {len(AIRPORTS)} airports x {res['seed'].n_unique()} planting seeds "
        f"({n_runs} airport-seed runs per row). RMSE and bias in seconds of taxi time. "
        "d_* = change against the unweighted regressor (negative = better). Weights are normalised "
        "to mean 1; w_max is after normalising, w_ess the Kish effective sample share.", "",
        "## RMSE: leaderboard target (recorded) and reconstruction target (true)", "",
        md_table(t1, ".2f"), "",
        "## Bias of the reconstructed true taxi, by true pushback delay (min)", "",
        md_table(t2, ".1f"), "",
        "## Selection-induced bias, by true pushback delay (min)", "",
        "The bias above includes ordinary regression to the mean, which is present with no copying "
        "at all: a conditional-mean model over-predicts short true values and under-predicts long "
        "ones. Subtracting the flat / unweighted bias for the same feature set leaves the part caused "
        "by delay-dependent copying, plus whatever the weights add.", "",
        md_table(t3, ".1f"), "",
        "## Estimated copy probability vs planted", "",
        "![pi curves](pi_curves.png)", "",
    ]
    with open(os.path.join(out_dir, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(txt) + "\n")
    print("\n".join(txt))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="research/swap_scan/out/ipw")
    ap.add_argument("--report-only", action="store_true", help="rebuild REPORT.md from results.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.report_only:
        report(pl.read_csv(os.path.join(a.out, "results.csv")), a.out)
        return
    data = load(a.raw)
    res, curves = run(data, a.seeds, a.out)
    curves.write_csv(os.path.join(a.out, "pi_curves.csv"))
    plot_curves(curves, os.path.join(a.out, "pi_curves.png"))
    report(res, a.out)


if __name__ == "__main__":
    sys.exit(main())
