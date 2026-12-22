"""Choose the gate's size on the ten non-holdout months (Jan/Jul 2025 are never scored here).

Leave-one-month-out over the responsibilities of one EM run (cache/swap_em/resp_holdout_fast.parquet):
the gate is refit without the month, then scored on it with the cross-fitted clean model.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import em  # noqa: E402
import run_dep as R  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

VARIANTS = {   # leaves, min_leaf, rounds at eta 0.03, stake power
    "63/100": (63, 100, 200, 0.0), "63/20": (63, 20, 150, 0.0), "15/20": (15, 20, 300, 0.0), "31/5": (31, 5, 200, 0.0),
    "63/100 s.5": (63, 100, 200, 0.5), "63/20 s.5": (63, 20, 150, 0.5), "15/20 s.5": (15, 20, 300, 0.5),
    "63/20 s1": (63, 20, 150, 1.0), "15/20 s1": (15, 20, 300, 1.0), "15/20 s.25": (15, 20, 300, 0.25),
    "63/20 s1.5": (63, 20, 150, 1.5), "63/20 s2": (63, 20, 150, 2.0), "63/50 s1": (63, 50, 150, 1.0), "63/100 s1": (63, 100, 200, 1.0),
    "63/20 s1 x5": (63, 20, 150, 1.0, 5),
}


def data(apt):
    r = pl.read_parquet(R.PRED / "resp_holdout_fast.parquet")
    lab = pl.read_parquet(R.FEAT / "labels2025.parquet").filter(pl.col("ADEP_mvt") == apt).select("MVT_ID_mvt", "taxi", "ym", "RUNWAY_mvt", "STAND_mvt", "ADEP_mvt")
    d = r.join(lab, on="MVT_ID_mvt").join(R.raw_times(R.prc_scan_glob()).drop("ADEP_mvt"), on="MVT_ID_mvt")
    f = R.apply_priors(pl.read_parquet(R.FEAT / "train2025.parquet"), R.fit_priors(lab.filter(pl.col("MVT_ID_mvt").is_in(d["MVT_ID_mvt"].implode()))))
    f = d.select("MVT_ID_mvt").join(f, on="MVT_ID_mvt", how="left", maintain_order="left")
    return d, *R._matrix(f)[:3]


def job(a):
    apt, vname = a
    em.THREADS = 3
    d, X, _, cats = data(apt)
    y, T, ym, f = d["taxi"].to_numpy().astype(float), d["MVT_TIME_UTC_mvt"].to_numpy(), d["ym"].to_numpy(), d["f_cf"].to_numpy()
    refs = {"SCHED_TIME_UTC_mvt": d["SCHED_TIME_UTC_mvt"].to_numpy()}
    off = {"LIRF": 0, "LSZH": 180}[apt]     # development script only; run_dep.py takes these from the scanner
    sw = [em.Swap(apt, "copy", "SCHED_TIME_UTC_mvt", off, 0.1, 0.9)]
    r = np.column_stack([1 - d["r1"].to_numpy(), d["r1"].to_numpy()])
    V = em.story_values(T, refs, sw, f)
    lv, ml, nr, pw, bags = (*VARIANTS[vname], 1)[:5]
    stake = np.maximum(np.abs(V[:, 1] - V[:, 0]), 60.0) ** pw
    stake /= stake.mean()
    out = np.empty(y.size)
    for m in np.unique(ym):
        a_, b_ = ym != m, ym == m
        G = [em.fit_gate(em.LgbCfg(0.03, nr, lv, ml, seed=42 + i), X[a_], r[a_] * stake[a_, None], cats) for i in range(bags)]
        out[b_] = em.blend(np.mean([g(X[b_]) for g in G], 0), V[b_])
    ok = y >= 0
    e2 = (out - y) ** 2
    s = lambda k: float(np.sqrt(e2[k].mean()))  # noqa: E731
    return apt, vname, s(ok), s(ok & (y <= 18000)), s(ok & (y <= 7200)), [round(s(ok & (ym == m))) for m in np.unique(ym)]


if __name__ == "__main__":
    jobs = [("LIRF", v) for v in VARIANTS] + [("LSZH", "63/100"), ("LSZH", "63/20 s1")]
    if len(sys.argv) > 1:
        jobs = [j for j in jobs if j[1] in sys.argv[1:]]
    with ProcessPoolExecutor(5) as ex:
        for r in ex.map(job, jobs):
            print(r, flush=True)
