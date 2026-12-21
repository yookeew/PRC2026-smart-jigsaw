"""Real-data step 2: hole-estimated copy probability at LIRF / LSZH, and holdout RMSE of
the production pipeline with the regressor unweighted vs inverse-probability weighted.

Expected (ipw_bench.py): no gain on the recorded label. This is the real-data test.

2a. Positive-only hole estimate (same estimator as the benchmark): own non-echo delay
    histogram (training months) against the pooled shape of the other eight airports,
    scaled on 8..40 min; pi_hat restricted to delays >= 1 min.
2b. fit.py's fit_predict_months logic, reproduced here with one change: the regressor
    takes sample weights. Everything else is fit.py's own code (priors, group
    encodings, feature matrix, train-target rules, echo classifier, reconstruction).
    Weights w = 1 / (1 - pi_hat(d)) on LIRF and LSZH training rows, 1 elsewhere;
    cap 5 and cap 2.5; normalised to mean 1. Engine LightGBM (CatBoost on CPU takes
    hours per fit); production settings otherwise: target mixed, Huber alpha 800,
    eta 0.02, early stopping on June. The echo classifier is fitted once and shared.

Read-only on cache/ and src/. Writes research/swap_scan/out/ipw_real/.

Usage: python research/swap_scan/ipw_real.py [--rounds 8000] [--variants none,cap5,cap2.5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features.encode import (  # noqa: E402
    _ECHO_ABS_D, add_group_encodings_oof, apply_group_encodings, apply_priors,
    fit_group_encodings, fit_priors,
)
from models import fit as F  # noqa: E402
from ipw_bench import estimate_pi, pi_lookup  # noqa: E402

OUT = ROOT / "research" / "swap_scan" / "out" / "ipw_real"
WEIGHTED = ("LIRF", "LSZH")


# ---------------------------------------------------------------------------
def _fit_lgb_w(X, y, cats, *, w=None, eta, rounds, es, valid, seed, objective, alpha):
    """fit._fit_lgb with sample weights; identical parameters otherwise."""
    import lightgbm as lgb
    params = dict(objective=objective, metric="rmse", learning_rate=eta, num_leaves=255,
                  min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  max_bin=127, deterministic=True, force_row_wise=True, seed=seed, num_threads=0, verbose=-1)
    if alpha is not None:
        params["alpha"] = alpha
    ds = lgb.Dataset(X, label=y, weight=w, categorical_feature=cats, free_raw_data=False)
    vds = lgb.Dataset(valid[0], label=valid[1], reference=ds, categorical_feature=cats, free_raw_data=False)
    m = lgb.train(params, ds, num_boost_round=rounds, valid_sets=[vds],
                  callbacks=[lgb.early_stopping(es, verbose=False)])
    return m, (m.best_iteration or rounds)


# ---------------------------------------------------------------------------
def hole_estimates(lab: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    """pi_hat per airport (positive delays only) from training-month non-echo rows."""
    tr = lab.filter(~pl.col("ym").is_in(F.HOLDOUT_MONTHS) & pl.col("d").is_not_null()
                    & (pl.col("d").abs() >= _ECHO_ABS_D))
    peers = tr.filter(~pl.col("ADEP_mvt").is_in(WEIGHTED))["d"].to_numpy().astype(float)
    est, rows = {}, []
    for apt in WEIGHTED:
        own = tr.filter(pl.col("ADEP_mvt") == apt)
        variants = {"as_trained": own}
        if apt == "LSZH":  # for information: the +180 s copies counted as copied, not as delays
            variants["without_copy180"] = own.filter((pl.col("d") - 180).abs() > 6)
        for vname, sub in variants.items():
            pi, edges = estimate_pi(sub["d"].to_numpy().astype(float), peers)
            pi = np.where(edges[:-1] >= 1, pi, 0.0)   # positive delays only (bin [0,1) cut by the echo rule)
            if vname == "as_trained":
                est[apt] = (pi, edges)
            h_own, _ = np.histogram(sub["d"].to_numpy() / 60.0, bins=edges)
            for lo, p, h in zip(edges[:-1], pi, h_own):
                if 0 <= lo < 15:
                    rows.append({"apt": apt, "variant": vname, "minute": int(lo), "rows": int(h), "pi_hat": float(p),
                                 "weight_raw": 1 / (1 - p), "weight_cap5": min(1 / (1 - p), 5.0),
                                 "weight_cap2.5": min(1 / (1 - p), 2.5)})
    return est, pl.DataFrame(rows)


def row_weights(tr_lab: pl.DataFrame, est: dict, cap: float | None) -> np.ndarray:
    d = tr_lab["d"].fill_null(0).to_numpy().astype(float)
    apt = tr_lab["ADEP_mvt"].to_numpy()
    w = np.ones(d.size)
    for a, (pi, edges) in est.items():
        sel = apt == a
        p = pi_lookup(pi, edges, d[sel])
        wa = 1.0 / (1.0 - p)
        w[sel] = wa if cap is None else np.minimum(wa, cap)
    return w


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=F.ROUNDS)
    ap.add_argument("--eta", type=float, default=F.ETA)
    ap.add_argument("--variants", default="none,cap5,cap2.5")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    feats = pl.read_parquet(F.FEAT_DIR / "train2025.parquet")
    feats_ho = pl.read_parquet(F.FEAT_DIR / "holdout_gap2025.parquet")
    lab = pl.read_parquet(F.FEAT_DIR / "labels2025.parquet")
    lab = lab.join(feats.select("MVT_ID_mvt", "AIRCRAFT_OPERATOR_flt"), on="MVT_ID_mvt", how="left")

    # ---- 2a
    est, pitab = hole_estimates(lab)
    pitab.write_csv(OUT / "pi_hat.csv")
    print(pitab.filter(pl.col("minute") <= 10), flush=True)

    # ---- 2b: fit_predict_months with weights (fit.py lines 557-674, regressor weighted)
    ho_lab = lab.filter(pl.col("ym").is_in(F.HOLDOUT_MONTHS))
    pred_feats = feats_ho.join(ho_lab.select("MVT_ID_mvt"), on="MVT_ID_mvt")
    fit_months = F.TRAIN_MONTHS
    tr_lab = lab.filter(pl.col("ym").is_in(fit_months))
    priors = fit_priors(tr_lab)
    f_tr = apply_priors(feats.join(tr_lab.select("MVT_ID_mvt"), on="MVT_ID_mvt"), priors)
    f_pr = apply_priors(pred_feats, priors)
    tr_lab = f_tr.select("MVT_ID_mvt").join(tr_lab, on="MVT_ID_mvt")
    f_tr = add_group_encodings_oof(f_tr, tr_lab)
    f_pr = apply_group_encodings(f_pr, fit_group_encodings(tr_lab))
    Xtr, names, cats, categories = F._matrix(f_tr)
    d_tr = tr_lab["d"].to_numpy()
    taxi_tr = tr_lab["taxi"].to_numpy()
    iv = tr_lab["ym"].to_numpy() == F.VALID_MONTH
    anchor_tr = F._anchor(f_tr["aobt3_taxi"].cast(pl.Float64).to_numpy())
    print(f"frames ready {time.time() - t0:.0f}s  train rows {len(tr_lab):,}", flush=True)

    valid_d = ~np.isnan(d_tr)
    clf_model, clf_pred, clf_best, _ = F.fit_echo_classifier("lgb", Xtr, d_tr, valid_d & ~iv, valid_d & iv, cats)
    print(f"echo clf {time.time() - t0:.0f}s best={clf_best}", flush=True)
    Xpr, _, _, _ = F._matrix(f_pr, categories)
    Xpr = Xpr[names]
    pr_off = f_pr["sched_takeoff_offset"].to_numpy()
    echo_prob = clf_pred(clf_model, Xpr)
    nm_unmatched = f_pr["aobt3_taxi"].is_null().to_numpy()
    not_lirf = (f_pr["ADEP_mvt"] != "LIRF").to_numpy()
    prior_taxi = np.nan_to_num(f_pr["median_taxi_prior"].to_numpy())
    use_prior = nm_unmatched & not_lirf & ~np.isnan(prior_taxi)
    ceil = np.where(not_lirf, F.CEIL, F.LIRF_RAW_CEIL)
    ho = f_pr.select("MVT_ID_mvt", "ADEP_mvt").join(ho_lab.select("MVT_ID_mvt", "taxi", "d"), on="MVT_ID_mvt")
    assert ho["MVT_ID_mvt"].equals(f_pr["MVT_ID_mvt"])

    caps = {"none": "none", "cap5": 5.0, "cap2.5": 2.5, "raw": None}
    results, preds = [], {}
    for vname in a.variants.split(","):
        cap = caps[vname]
        recon = {}
        best = {}
        for t in ("flip", "direct"):
            keep, y = F._train_target(taxi_tr, d_tr, t, anchor_tr)
            trm, vam = keep & ~iv, keep & iv
            w = None
            if cap != "none":
                w_all = row_weights(tr_lab, est, cap)
                w = w_all[trm] / w_all[trm].mean()
            m, bi = _fit_lgb_w(Xtr[trm], y[trm], cats, w=w, eta=a.eta, rounds=a.rounds, es=F.EARLY_STOP,
                               valid=(Xtr[vam], y[vam]), seed=42, objective=F.LOSS_OBJECTIVE["huber"]["lgb"],
                               alpha=F.HUBER_ALPHA)
            raw = m.predict(Xpr, num_iteration=bi)
            raw_taxi = (pr_off - raw) if t == "flip" else raw
            recon[t] = F._reconstruct_taxi(pr_off, raw_taxi, echo_prob, use_prior, prior_taxi, ceil)
            best[t] = bi
            print(f"{vname} {t}: best_iter={bi}  {time.time() - t0:.0f}s", flush=True)
        pred = np.where(~not_lirf, recon["flip"], recon["direct"])   # target "mixed"
        preds[vname] = pred
        ev = ho.with_columns(pred=pl.Series(pred)).filter(pl.col("taxi") >= 0)
        r = {"variant": vname, "best_flip": best["flip"], "best_direct": best["direct"],
             "rmse_all": F._rmse(ev["pred"], ev["taxi"]), "n": ev.height}
        for apt in sorted(ev["ADEP_mvt"].unique().to_list()):
            e = ev.filter(pl.col("ADEP_mvt") == apt)
            r[f"rmse_{apt}"] = F._rmse(e["pred"], e["taxi"])
        results.append(r)
        pl.DataFrame(results).write_csv(OUT / "holdout_rmse.csv")
        ho.with_columns(pred=pl.Series(pred)).write_parquet(OUT / f"holdout_pred_{vname}.parquet")

    res = pl.DataFrame(results)
    (OUT / "run_meta.json").write_text(json.dumps({"rounds": a.rounds, "eta": a.eta, "clf_best": clf_best,
                                                   "seconds": time.time() - t0}, indent=1))
    print(res, flush=True)


if __name__ == "__main__":
    main()
