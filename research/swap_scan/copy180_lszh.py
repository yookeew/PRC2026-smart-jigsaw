"""Add the LSZH SCHED+180 s copy to the current model and measure Zurich's holdout RMSE.

Current model = production chain replayed on the Jan + Jul 2025 holdout
(cache/v50/chain_all.parquet, column `pred`). Nothing in the pipeline is touched.

Copy hypothesis: BLOCK_TIME = SCHED + 180 s, so recorded taxi = (T - SOBT) - 180.
A LightGBM classifier P(copy180) = P(|d - 180| <= 6 s) is fit on LSZH rows of the 10
training months (early stopping on 2025-06, the production VALID_MONTH), then predicts
the holdout out of sample. Blend:  new = (1 - p) * pred + p * clip(offset - 180, 0).

Writes research/swap_scan/out/copy180/{summary.csv, holdout_lszh.parquet, REPORT.md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
FEAT = ROOT / "cache" / "features"
CHAIN = ROOT / "cache" / "v50" / "chain_all.parquet"
OUT = Path(__file__).resolve().parent / "out" / "copy180"
HOLDOUT = ["2025-01", "2025-07"]
VALID = "2025-06"
APT = "LSZH"
SHIFT, TOL = 180, 6
DROP = {"MVT_ID_mvt", "ADEP_mvt", "T", "SOBT", "inbound_mvt_id"}
SEED = 0


def _prep(df: pl.DataFrame, cat_levels: dict | None = None):
    cols = [c for c in df.columns if c not in DROP]
    sch = df.select(cols).schema
    cats = [c for c, t in sch.items() if t in (pl.Utf8, pl.Categorical, pl.String)]
    if cat_levels is None:
        cat_levels = {c: sorted(df[c].drop_nulls().cast(pl.Utf8).unique().to_list()) for c in cats}
    out = {}
    for c in cols:
        if c in cats:
            m = {v: i for i, v in enumerate(cat_levels[c])}
            out[c] = df[c].cast(pl.Utf8).replace_strict(m, default=None, return_dtype=pl.Int32)
        elif sch[c] == pl.Boolean:
            out[c] = df[c].cast(pl.Float32)
        elif isinstance(sch[c], (pl.Duration, pl.Datetime)):
            continue
        else:
            out[c] = df[c].cast(pl.Float32)
    X = pl.DataFrame(out).to_pandas()
    for c in cats:
        X[c] = X[c].astype("category")
    return X, cat_levels


def _boot(e0, e1, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(e0)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d.append(np.sqrt(e1[i].mean()) - np.sqrt(e0[i].mean()))
    return np.percentile(d, [2.5, 97.5])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lab = pl.read_parquet(FEAT / "labels2025.parquet").with_columns(pl.col("MVT_ID_mvt").cast(pl.Int64))
    tr = (pl.read_parquet(FEAT / "train2025.parquet").filter(pl.col("ADEP_mvt") == APT)
          .with_columns(pl.col("MVT_ID_mvt").cast(pl.Int64))
          .join(lab.select("MVT_ID_mvt", "d", "taxi", "ym"), on="MVT_ID_mvt")
          .filter(~pl.col("ym").is_in(HOLDOUT) & pl.col("d").is_not_null()))
    ho = (pl.read_parquet(FEAT / "holdout_gap2025.parquet").filter(pl.col("ADEP_mvt") == APT)
          .with_columns(pl.col("MVT_ID_mvt").cast(pl.Int64))
          .join(lab.select("MVT_ID_mvt", "d", "taxi", "ym"), on="MVT_ID_mvt")
          .join(pl.read_parquet(CHAIN).with_columns(pl.col("MVT_ID_mvt").cast(pl.Int64)),
                on="MVT_ID_mvt")
          .filter(pl.col("taxi").is_not_null()))

    y_tr = ((tr["d"] - SHIFT).abs() <= TOL).to_numpy().astype(float)
    feat_cols = [c for c in tr.columns if c not in {"d", "taxi", "ym"}]
    X_all, levels = _prep(tr.select(feat_cols))
    va = (tr["ym"] == VALID).to_numpy()
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, max_bin=127,
                  seed=SEED, deterministic=True, force_row_wise=True, verbose=-1)
    dtr = lgb.Dataset(X_all[~va], y_tr[~va])
    dva = lgb.Dataset(X_all[va], y_tr[va], reference=dtr)
    m = lgb.train(params, dtr, 3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    best = m.best_iteration
    # refit on all 10 training months at the early-stopped size (production convention)
    m = lgb.train(params, lgb.Dataset(X_all, y_tr), best)

    X_ho, _ = _prep(ho.select(feat_cols), levels)
    p = m.predict(X_ho)
    off = ho["sched_takeoff_offset"].to_numpy().astype(float)
    pred = ho["pred"].to_numpy()
    taxi = ho["taxi"].to_numpy()
    is_copy = (np.abs(ho["d"].to_numpy() - SHIFT) <= TOL)
    copy_taxi = np.clip(off - SHIFT, 0, None)
    new = (1 - p) * pred + p * copy_taxi

    e0, e1 = (pred - taxi) ** 2, (new - taxi) ** 2
    rows = []
    for name, mask in [("LSZH all", np.ones_like(is_copy)), ("copy180 rows", is_copy),
                       ("other rows", ~is_copy)]:
        lo, hi = _boot(e0[mask], e1[mask])
        r0, r1 = np.sqrt(e0[mask].mean()), np.sqrt(e1[mask].mean())
        rows.append(dict(slice=name, n=int(mask.sum()), rmse_current=r0, rmse_with_copy180=r1,
                         delta=r1 - r0, ci_lo=lo, ci_hi=hi))
    for mo in HOLDOUT:
        mask = (ho["ym"] == mo).to_numpy()
        lo, hi = _boot(e0[mask], e1[mask])
        r0, r1 = np.sqrt(e0[mask].mean()), np.sqrt(e1[mask].mean())
        rows.append(dict(slice=f"LSZH {mo}", n=int(mask.sum()), rmse_current=r0,
                         rmse_with_copy180=r1, delta=r1 - r0, ci_lo=lo, ci_hi=hi))
    summ = pl.DataFrame(rows)
    summ.write_csv(OUT / "summary.csv")
    ho.select("MVT_ID_mvt", "ym", "taxi", "d", "pred").with_columns(
        p_copy180=pl.Series(p), pred_with_copy180=pl.Series(new)).write_parquet(OUT / "holdout_lszh.parquet")

    # calibration of p on the holdout
    cal = (pl.DataFrame({"p": p, "y": is_copy.astype(float)})
           .with_columns(dec=pl.col("p").qcut(10, labels=[str(i) for i in range(1, 11)]))
           .group_by("dec").agg(n=pl.len(), pred=pl.col("p").mean(), obs=pl.col("y").mean())
           .sort(pl.col("dec").cast(pl.Int32)))
    meta = dict(best_iter=best, train_rows=len(tr), train_rate=float(y_tr.mean()),
                holdout_rows=len(ho), holdout_rate=float(is_copy.mean()), mean_p=float(p.mean()))
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=1))
    with pl.Config(tbl_rows=20, tbl_cols=10, float_precision=3):
        print(json.dumps(meta, indent=1))
        print(summ)
        print(cal)


if __name__ == "__main__":
    main()
