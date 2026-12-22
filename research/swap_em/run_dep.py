"""Algorithm 2 on PRC departures, one test split at a time.

    python research/swap_em/run_dep.py --test 2025-08            # one left-out month
    python research/swap_em/run_dep.py --test 2025-01 2025-07    # the competition holdout
    python research/swap_em/run_dep.py --test 2026               # fit on all 2025, predict 2026
    --fast   small final fit (for development only)
    --naive  the same final regressor on all rows, no swaps (the "knows nothing" baseline)
    --recon  also fit the IPW-weighted reconstruction head (column `recon`, never in `pred`)

For each split: (1) scan the training months for swaps, (2) EM rounds on a subsample (direct head),
(3) one full-size fit of both clean heads (direct taxi, flip d) and the gates; each airport picks its head on
the early-stopping month, (4) predict the test rows. 2026: refit on all 12 months at 1.1x the rounds.
Splits match the hand-built pipeline's (src/models/fit.py): the ten OOF folds never train on
Jan/Jul 2025, the holdout uses the gap frame, early stopping is on June (May when June is out).
Same features and same full-size LightGBM settings; none of the hand-made echo inputs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "research" / "swap_scan", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import prc_scan  # noqa: E402
from em import (LgbCfg, blend, e_step, fit_clean, fit_gate, fit_noise, init_resp, mask_gate,  # noqa: E402
                replace, story_values, swaps_from_scan)
from features.encode import apply_priors, fit_priors  # noqa: E402
from models.fit import HOLDOUT_MONTHS, LABEL_HI, LABEL_LO, TRAIN_MONTHS, _matrix, oof_valid_month  # noqa: E402

FEAT = ROOT / "cache" / "features"
OUT = ROOT / "research" / "swap_em" / "out"
PRED = ROOT / "cache" / "swap_em"                    # per-row predictions, local only
REFS = [c for c in prc_scan.REFS]
EM_CFG = LgbCfg(0.1, 250, 63, 50)                    # EM rounds, on the subsample
GATE_EM = LgbCfg(0.05, 150, 31, 50)
FULL = LgbCfg(0.02, 8000, 255, 100, es=150)          # = the hand-built pipeline's regressor
GATE_FULL = LgbCfg(0.02, 3000, 63, 100, es=150)
FAST = LgbCfg(0.1, 600, 127, 100, es=50)
EM_ROUNDS, SUB_SWAP, SUB_OTHER = 6, 0.5, 0.1


def raw_times(path) -> pl.DataFrame:
    return (pl.scan_parquet(path).filter(pl.col("PHASE_mvt") == "DEP")
            .select("MVT_ID_mvt", "ADEP_mvt", *[pl.col(c).dt.epoch("s").cast(pl.Float64).alias(c) for c in prc_scan.TS_COLS])
            .collect())


def scan(train: pl.DataFrame):
    """The scanner on the training departures only."""
    df = train.with_columns(pl.col("ADEP_mvt").alias("apt"), phase=pl.lit("DEP"), year=pl.lit(2025),
                            **{c: pl.col(c).cast(pl.Int64) for c in prc_scan.TS_COLS})
    fl = prc_scan.scan_frame(df).filter("flag")
    block, refs = {}, {}
    for (a,), g in train.group_by("ADEP_mvt"):
        block[a] = g[prc_scan.LABEL].to_numpy()
        refs[a] = {c: g[c].to_numpy() for c in REFS}
    return swaps_from_scan(fl, block, refs), fl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--naive", action="store_true")
    ap.add_argument("--recon", action="store_true", help="also fit the IPW-weighted reconstruction head")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *m: print(f"[{time.time() - t0:5.0f}s]", *m, flush=True)  # noqa: E731
    year26 = a.test == ["2026"]
    holdout = set(a.test) == set(HOLDOUT_MONTHS)
    tag = "2026" if year26 else "holdout" if holdout else a.test[0]
    tag += "_fast" if a.fast else ""

    # ---------------------------------------------------------------- data
    lab = pl.read_parquet(FEAT / "labels2025.parquet")
    months = tuple(f"2025-{i:02d}" for i in range(1, 13)) if year26 else \
        tuple(m for m in TRAIN_MONTHS if m not in a.test)
    valid = oof_valid_month(a.test[0])
    raw = raw_times(prc_scan_glob())
    tr = (lab.filter(pl.col("ym").is_in(months)).select("MVT_ID_mvt", "ym", "taxi", "RUNWAY_mvt", "STAND_mvt")
          .join(raw, on="MVT_ID_mvt", how="inner"))
    swaps, flagged = scan(tr)
    log(f"train {months[0]}..{months[-1]} ({tr.height:,} rows), early stopping on {valid}")
    for s in sum(swaps.values(), []):
        log("  scanner:", s)

    priors = fit_priors(tr)
    f_tr = apply_priors(pl.read_parquet(FEAT / "train2025.parquet").join(tr.select("MVT_ID_mvt"), on="MVT_ID_mvt"), priors)
    tr = f_tr.select("MVT_ID_mvt").join(tr, on="MVT_ID_mvt", how="left", maintain_order="left")
    if year26:
        f_te, te = pl.read_parquet(FEAT / "ranking.parquet"), raw_times(ROOT / "data" / "ranking" / "final_ranking.parquet")
    else:
        ids = lab.filter(pl.col("ym").is_in(a.test)).select("MVT_ID_mvt")
        f_te = pl.read_parquet(FEAT / ("holdout_gap2025.parquet" if holdout else "train2025.parquet")).join(ids, on="MVT_ID_mvt")
        te = raw.join(ids, on="MVT_ID_mvt")
    f_te = apply_priors(f_te, priors)
    te = f_te.select("MVT_ID_mvt").join(te, on="MVT_ID_mvt", how="left", maintain_order="left")
    assert not set(te["MVT_ID_mvt"]) & set(tr["MVT_ID_mvt"])

    X, names, cats, catmap = _matrix(f_tr)
    Xte = _matrix(f_te, catmap)[0][names]
    del f_tr, f_te
    assert not {"taxi", "d", "BLOCK_TIME_UTC_mvt"} & set(names)
    y = tr["taxi"].to_numpy().astype(float)
    apt, ym = tr["ADEP_mvt"].to_numpy(), tr["ym"].to_numpy()
    T = tr["MVT_TIME_UTC_mvt"].to_numpy()
    R = {c: tr[c].to_numpy() for c in REFS}
    at = lambda i: {c: v[i] for c, v in R.items()}  # noqa: E731
    keep = (y >= LABEL_LO) & (y <= LABEL_HI)          # the hand-built pipeline's label window, kept
    w = np.ones(y.size)
    rows = {p: np.flatnonzero(apt == p) for p in swaps}
    resp = {p: init_resp(y[i], T[i], at(i), swaps[p]) for p, i in rows.items()}
    log(f"features {X.shape}")

    # ---------------------------------------------------------------- EM on a subsample
    history, f_cf = [], {}
    if not a.naive:
        rng = np.random.default_rng(0)
        in_sub = rng.uniform(size=y.size) < np.where(np.isin(apt, list(swaps)), SUB_SWAP, SUB_OTHER)
        half = np.isin(ym, months[::2]).astype(int)   # cross-fit by alternate months
        sub = {p: i[in_sub[i]] for p, i in rows.items()}
        r = {p: resp[p][in_sub[i]] for p, i in rows.items()}
        for it in range(1, EM_ROUNDS + 1):
            last = it == EM_ROUNDS
            for p in swaps:
                w[sub[p]] = r[p][:, 0]
            F = {h: fit_clean(EM_CFG, X[m], y[m], w[m], cats)
                 for h in (0, 1) for m in [in_sub & keep & (half != h)]}
            for p, i in rows.items():
                s = sub[p]
                G = {h: fit_gate(GATE_EM, X.iloc[s[half[s] != h]], r[p][half[s] != h], cats) for h in (0, 1)}
                j = i if last else s                  # last round: every row of the airport
                f, pi = np.empty(j.size), np.empty((j.size, len(swaps[p]) + 1))
                for h in (0, 1):
                    b = half[j] == h
                    f[b], pi[b] = F[h].predict(X.iloc[j[b]]), G[h](X.iloc[j[b]])
                pi = mask_gate(pi, story_values(T[j], at(j), swaps[p], f))
                ok = keep[s]
                fs = f[in_sub[i]] if last else f
                noise = fit_noise(y[s][ok] - fs[ok], fs[ok], r[p][ok, 0])
                new, ll = e_step(y[j], T[j], at(j), swaps[p], f, pi, noise)
                old = r[p]
                r[p] = new[in_sub[i]] if last else new
                if last:
                    resp[p], f_cf[p] = new, f
                rec = dict(airport=p, round=it, loglik=ll, change=float(np.abs(r[p] - old).max(1).mean()),
                           share=[round(float(v), 5) for v in r[p].mean(0)], nu=noise.nu, sigma=[round(v) for v in noise.sigma.tolist()])
                history.append(rec)
                log("  EM", json.dumps(rec))
        for p, i in rows.items():
            w[i] = resp[p][:, 0]

    # ---------------------------------------------------------------- one full-size fit
    # Two clean heads, as in the hand-built pipeline's "mixed" target: `direct` fits taxi, `flip` fits the
    # pushback delay d = (T - SCHED) - taxi. Each airport picks its head on the early-stopping month (scored
    # on the final blend, all labels), so nothing names an airport. In 2026 mode the chosen settings are
    # refit on all 12 months at 1.1x the early-stopping rounds, like the hand-built production refit.
    iv = ym == valid
    cfg = FAST if a.fast else FULL
    off = T - R["SCHED_TIME_UTC_mvt"]
    Tt, apt_t = te["MVT_TIME_UTC_mvt"].to_numpy(), te["ADEP_mvt"].to_numpy()
    Rt = {c: te[c].to_numpy() for c in REFS}
    off_t = Tt - Rt["SCHED_TIME_UTC_mvt"]
    heads = fit_heads(cfg, X, y, off, w, keep, iv, cats, log)
    gates = {}
    if not a.naive:
        for p, i in rows.items():
            tv, vv = ~iv[i], iv[i]
            gates[p] = fit_gate(GATE_FULL, X.iloc[i[tv]], resp[p][tv], cats, (X.iloc[i[vv]], resp[p][vv]))
            log(f"gate {p}: {gates[p].rounds} rounds")

    # head per airport, on the early-stopping month
    choice, sel_tab = {}, []
    v_idx = np.flatnonzero(iv & (y >= 0))
    hv = head_values(heads, X.iloc[v_idx], off[v_idx])
    for p in np.unique(apt[v_idx]):
        j = apt[v_idx] == p
        sc = {}
        for h, f in hv.items():
            pv = f[j]
            if p in gates:
                V = story_values(T[v_idx][j], at(v_idx[j]), swaps[p], f[j])
                pv = blend(mask_gate(gates[p](X.iloc[v_idx[j]]), V), V)
            sc[h] = float(np.sqrt(np.mean((pv - y[v_idx][j]) ** 2)))
        choice[p] = min(sc, key=sc.get)
        sel_tab.append(dict(airport=p, **{f"rmse_{h}": round(v, 1) for h, v in sc.items()}, head=choice[p]))
        log(f"head {p}: {choice[p]}  " + "  ".join(f"{h} {v:.1f}" for h, v in sc.items()))

    if year26:   # refit on every month, rounds from early stopping
        heads = {h: (refit(cfg, m, X, t, w, k, cats), n, t, k) for h, (m, n, t, k) in heads.items()}
        if not a.naive:
            gates = {p: fit_gate(replace(GATE_FULL, rounds=max(200, round(1.1 * g.rounds)), es=0),
                                 X.iloc[rows[p]], resp[p], cats) for p, g in gates.items()}
        log("refit on all 12 months")

    ht = head_values(heads, Xte, off_t)
    f_sel = np.array([ht[choice.get(p, "direct")][n] for n, p in enumerate(apt_t)])
    pred, p_swap = f_sel.copy(), np.zeros(f_sel.size)
    for p, g in gates.items():
        j = np.flatnonzero(apt_t == p)
        V = story_values(Tt[j], {c: v[j] for c, v in Rt.items()}, swaps[p], f_sel[j])
        pi = mask_gate(g(Xte.iloc[j]), V)
        pred[j], p_swap[j] = blend(pi, V), 1 - pi[:, 0]
        log(f"{p}: mean P(swap) {p_swap[j].mean():.3f}")

    # reconstruction head: the same clean fit, re-weighted by 1/(1 - pi(d)) on the swap airports (Yuqi's
    # positive-delay hole estimate, cap 5). Its value estimates E[true taxi | x]; it never enters `pred`.
    recon = np.full(f_sel.size, np.nan)
    pi_tab = []
    if a.recon and not a.naive:
        w_rec, pi_tab = ipw_weights(y, off, apt, w, keep & ~iv, rows)
        need = {choice[p] for p in rows}
        rh = fit_heads(cfg, X, y, off, w_rec, keep, iv, cats, log, only=need)
        if year26:
            rh = {h: (refit(cfg, m, X, t, w_rec, k, cats), n, t, k) for h, (m, n, t, k) in rh.items()}
        rv = head_values(rh, Xte, off_t)
        for p in rows:
            j = apt_t == p
            recon[j] = rv[choice[p]][j]

    PRED.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = ("naive_" if a.naive else "em_") + tag
    te.select("MVT_ID_mvt").with_columns(pred=pl.Series(pred), clean=pl.Series(f_sel), p_swap=pl.Series(p_swap),
                                         recon=pl.Series(recon),
                                         head=pl.Series([choice.get(p, "direct") for p in apt_t])) \
        .write_parquet(PRED / f"{name}.parquet")
    meta = dict(train_months=months, valid=valid, heads={h: int(v[1]) for h, v in heads.items()}, choice=sel_tab,
                seconds=round(time.time() - t0))
    if not a.naive:
        pl.concat([tr[i].select("MVT_ID_mvt").with_columns(
            f_cf=pl.Series(f_cf[p]), **{f"r{k}": pl.Series(resp[p][:, k]) for k in range(resp[p].shape[1])}) for p, i in rows.items()], how="diagonal") \
            .write_parquet(PRED / f"resp_{tag}.parquet")
        meta |= dict(swaps=[vars(s) for v in swaps.values() for s in v], history=history,
                     gates={p: int(g.rounds) for p, g in gates.items()}, ipw=pi_tab)
    (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1))
    log("done ->", PRED / f"{name}.parquet")


HEADS = ("direct", "flip")
CEIL = 140000.0   # fit.py's ECHO_WIDE_CEIL: physical cap on any reconstructed taxi


def fit_heads(cfg, X, y, off, w, keep, iv, cats, log, only=HEADS):
    """{head: (model, early-stopping rounds, target, rows)}; flip's target is d = off - taxi."""
    out = {}
    for h in only:
        t = y if h == "direct" else off - y
        k = keep & ~np.isnan(t)
        a_, b_ = k & ~iv, k & iv
        m = fit_clean(cfg, X[a_], t[a_], w[a_], cats, (X[b_], t[b_], w[b_]))
        out[h] = (m, m.best_iteration or cfg.rounds, t, k)
        log(f"clean head {h}: {out[h][1]} rounds")
    return out


def refit(cfg, m, X, t, w, k, cats):
    return fit_clean(replace(cfg, rounds=max(200, round(1.1 * (m.best_iteration or cfg.rounds))), es=0),
                     X[k], t[k], w[k], cats)


def head_values(heads, X, off):
    """Taxi under each head, clipped to [0, CEIL]; flip falls back to direct where SCHED is missing."""
    v = {h: hd[0].predict(X) for h, hd in heads.items()}
    if "flip" in v:
        v["flip"] = off - v["flip"]
        if "direct" in v:
            v["flip"] = np.where(np.isnan(v["flip"]), v["direct"], v["flip"])
    return {h: np.clip(np.nan_to_num(x, nan=0.0), 0, CEIL) for h, x in v.items()}


def ipw_weights(y, off, apt, w, fit_rows, rows, cap=5.0):
    """w x min(1/(1 - pi(d)), cap) on swap airports. pi = ipw_bench.estimate_pi on positive delays only:
    the airport's non-copied delays (EM's r0 > 0.5) against the airports with no swap. |d| < 30 s is
    left out of both sides, as in ipw_real.py."""
    from ipw_bench import estimate_pi, pi_lookup
    d = off - y
    ok = fit_rows & ~np.isnan(d) & (np.abs(d) >= 30)
    peers = d[ok & ~np.isin(apt, list(rows))]
    out, tab = w.copy(), []
    for p, i in rows.items():
        own = d[i][ok[i] & (w[i] > 0.5)]
        pi, edges = estimate_pi(own, peers)
        pi = np.where(edges[:-1] >= 1, pi, 0.0)
        out[i] = w[i] * np.minimum(1.0 / (1.0 - pi_lookup(pi, edges, np.nan_to_num(d[i]))), cap)
        tab += [dict(airport=p, minute=int(lo), pi=round(float(q), 3)) for lo, q in zip(edges[:-1], pi) if 0 <= lo < 15]
    return out, tab


def prc_scan_glob():
    return str(ROOT / "data" / "raw" / "training_2025-*.parquet")


if __name__ == "__main__":
    main()
