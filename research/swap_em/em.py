"""Algorithm 2: EM over the swap formulas the scanner found, built on LightGBM.

Every label is explained by one of K+1 stories:
  0  clean    y = f(x) + noise                (f = LightGBM regressor)
  k  copy     off-block = ref_k + v_k         -> y = T - ref_k - v_k, +-COPY_HALF s
  k  shift    off-block = true + s_k          -> y = f(x) - s_k + noise
P(story | x) is a LightGBM classifier (the gate), one per airport that has swaps.

  E-step   r_ik = P(story k | x_i, y_i), from predictions of models that did not see row i
  M-step   refit f on rows weighted by r_i0; refit the gate on the soft labels r_i
Prediction (y unknown): E[y | x] = sum_k P(k | x) * (value under story k).

Nothing here names an airport, an offset or a column: they all arrive in `Swap` rows built from
the scanner's output (`swaps_from_scan`). Times are epoch seconds; y is taxi-out in seconds.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "swap_scan"))
from swapstats import _phase_profile  # noqa: E402

COPY_HALF = 6        # the scanner's own copy half-width (share6)
SAME_AS = 0.9        # the scanner's own rule for "this is the same swap seen through another column"
PI_FLOOR = 1e-6


@dataclass(frozen=True)
class Swap:
    apt: str
    kind: str        # "copy" | "shift"
    ref: str         # reference column (used by copies; names the evidence for shifts)
    offset: int
    share: float     # excess share of rows, from the scanner
    in_band: float   # P(swapped | row sits in the copy band), from the scanner


def swaps_from_scan(flagged, block: dict[str, np.ndarray], refs: dict[str, dict[str, np.ndarray]]):
    """Scanner rows -> {airport: [Swap]}; a swap already explained by a larger one is dropped.

    flagged: scan_frame rows with flag=True. block[apt] / refs[apt][col]: label and reference times.
    """
    out: dict[str, list[Swap]] = {}
    rows = sorted(flagged.iter_rows(named=True), key=lambda r: -(r["share6"] if r["test"] == "copy" else r["share"]))
    for r in rows:
        kept = out.setdefault(r["apt"], [])
        if r["test"] == "shift":
            if not any(s.kind == "shift" and s.offset == r["offset_s"] for s in kept):
                kept.append(Swap(r["apt"], "shift", r["ref_col"], int(r["offset_s"]), float(r["share"]), np.nan))
            continue
        b, R = block[r["apt"]], refs[r["apt"]]
        t = R[r["ref_col"]] + r["offset_s"]
        inside = np.abs(b - t) <= COPY_HALF
        if any(np.mean(np.abs(R[s.ref][inside] + s.offset - t[inside]) <= COPY_HALF) >= SAME_AS
               for s in kept if s.kind == "copy"):
            continue
        kept.append(Swap(r["apt"], "copy", r["ref_col"], int(r["offset_s"]), float(r["share6"]),
                         float(np.clip(r["share6"] / r["share6_raw"], 0.01, 0.99))))
    return {a: s for a, s in out.items() if s}


# ------------------------------------------------------------------ densities
@dataclass
class Noise:
    """Student-t noise of the clean story, on a scale that grows with the predicted taxi."""
    nu: float
    edges: np.ndarray
    sigma: np.ndarray

    def logpdf(self, e, f):
        s = self.sigma[np.searchsorted(self.edges, f)]
        return stats.t.logpdf(e / s, self.nu) - np.log(s)


def fit_noise(e: np.ndarray, f: np.ndarray, w: np.ndarray, bins: int = 4) -> Noise:
    """Weighted ML by the usual t scale-mixture iterations; nu from a small grid."""
    edges = np.quantile(f, np.linspace(0, 1, bins + 1)[1:-1])
    b = np.searchsorted(edges, f)
    best = None
    for nu in (1.5, 2.0, 3.0, 5.0, 10.0):
        sig = np.full(bins, max(np.sqrt(np.average(np.minimum(np.abs(e), 600.0) ** 2, weights=w)), 5.0))
        for _ in range(25):
            u = (nu + 1) / (nu + (e / sig[b]) ** 2)
            sig = np.sqrt(np.bincount(b, w * u * e**2, bins) / np.maximum(np.bincount(b, w, bins), 1e-9))
            sig = np.maximum(sig, 5.0)
        n = Noise(nu, edges, sig)
        ll = np.sum(w * n.logpdf(e, f))
        if best is None or ll > best[0]:
            best = (ll, n)
    return best[1]


def comb(D: np.ndarray, v: int) -> np.ndarray:
    """How over-represented each row's second-of-the-minute is among ordinary labels.

    Whole-minute clocks put ordinary labels on a 60 s comb, so an honest label lands in the copy
    band more often than a smooth density says. Same profile as the scanner, window left out."""
    Ds = np.sort(D)
    phi = _phase_profile(Ds, v, np.bincount(Ds % 60, minlength=60))
    return 60.0 * np.maximum(phi[D % 60], 1e-4)


def story_values(T, refs, swaps, f, floor=0.0):
    """(n, K+1) value of y under each story; NaN where the story is impossible (reference missing)."""
    V = [f] + [T - refs[s.ref] - s.offset if s.kind == "copy" else f - s.offset for s in swaps]
    V = np.column_stack(V)
    return np.where(np.isnan(V), np.nan, np.maximum(V, floor))


def e_step(y, T, refs, swaps, f, pi, noise: Noise, r0=None):
    """Responsibilities r (n, K+1) and the mean log-likelihood. f, pi must be out-of-sample."""
    block = T - y
    L = np.full((y.size, len(swaps) + 1), -np.inf)
    L[:, 0] = noise.logpdf(y - f, f)
    copies = [s for s in swaps if s.kind == "copy"]
    if copies:
        big = max(copies, key=lambda s: s.share)
        D = block - refs[big.ref]
        ok = ~np.isnan(D)
        L[ok, 0] += np.log(comb(D[ok].astype(np.int64), big.offset))
    for k, s in enumerate(swaps, 1):
        if s.kind == "copy":
            near = np.abs(block - refs[s.ref] - s.offset) <= COPY_HALF   # NaN -> False
            L[near, k] = -np.log(2 * COPY_HALF + 1)
        else:
            L[:, k] = noise.logpdf(y - (f - s.offset), f)
    L += np.log(np.maximum(pi, PI_FLOOR))
    m = L.max(1, keepdims=True)
    P = np.exp(L - m)
    tot = P.sum(1, keepdims=True)
    return P / tot, float(np.mean(m[:, 0] + np.log(tot[:, 0])))


def init_resp(y, T, refs, swaps):
    """Round 0, straight from the scanner: a row in a copy band is swapped with the scanner's
    in-band probability. Shifts start from an E-step around the airport's median label, with the
    scanned shares as priors (a flat start lets the first f settle between the two humps)."""
    r = np.zeros((y.size, len(swaps) + 1))
    taken = np.zeros(y.size, bool)
    for k, s in enumerate(swaps, 1):
        if s.kind == "copy":
            near = (np.abs(T - y - refs[s.ref] - s.offset) <= COPY_HALF) & ~taken
            r[near, k] = s.in_band
            taken |= near
    r[:, 0] = np.maximum(1 - r[:, 1:].sum(1), 0)
    if any(s.kind == "shift" for s in swaps):
        f = np.full(y.size, np.median(y))
        pi = np.tile([0.0] + [s.share if s.kind == "shift" else 0.0 for s in swaps], (y.size, 1))
        pi[:, 0] = 1 - pi.sum(1)
        free = ~taken
        e = y - f
        mad = np.median(np.abs(e))
        q, _ = e_step(y, T, refs, swaps, f, pi, Noise(3.0, np.array([]), np.array([max(mad, 5.0)])))
        r[free] = q[free]
    return r


def mask_gate(pi, V):
    """Zero the stories that are impossible for a row, renormalise."""
    pi = np.where(np.isnan(V), 0.0, pi)
    return pi / pi.sum(1, keepdims=True)


def blend(pi, V):
    """E[y | x]."""
    return np.sum(mask_gate(pi, V) * np.nan_to_num(V), axis=1)


# ------------------------------------------------------------------ LightGBM
THREADS = int(os.environ.get("EM_THREADS", "0"))


@dataclass(frozen=True)
class LgbCfg:
    eta: float
    rounds: int
    leaves: int
    min_leaf: int
    es: int = 0
    seed: int = 42

    def params(self, **kw):
        return dict(learning_rate=self.eta, num_leaves=self.leaves, min_data_in_leaf=self.min_leaf,
                    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, max_bin=127,
                    deterministic=True, force_row_wise=True, seed=self.seed, num_threads=THREADS, verbose=-1, **kw)


def _train(cfg, params, X, y, w, cats, valid):
    import lightgbm as lgb
    ds = lgb.Dataset(X, label=y, weight=w, categorical_feature=cats)
    kw = {}
    if valid is not None and cfg.es:
        kw = dict(valid_sets=[lgb.Dataset(valid[0], label=valid[1], weight=valid[2], reference=ds,
                                          categorical_feature=cats)],
                  callbacks=[lgb.early_stopping(cfg.es, verbose=False)])
    return lgb.train(cfg.params(**params), ds, num_boost_round=cfg.rounds, **kw)


def fit_clean(cfg: LgbCfg, X, y, w, cats, valid=None, huber=800.0):
    return _train(cfg, dict(objective="huber", alpha=huber, metric="rmse"), X, y, w, cats, valid)


def _soft(X, r):
    """Soft labels -> one weighted row per (row, story) with non-negligible responsibility."""
    i, k = np.nonzero(r > 1e-4)
    return X.iloc[i], k, r[i, k]


def fit_gate(cfg: LgbCfg, X, r, cats, valid=None):
    """Classifier of the story from x, trained on the soft labels r. Returns a predict function."""
    K = r.shape[1]
    Xs, ys, ws = _soft(X, r)
    v = _soft(*valid) if valid is not None else None
    if K == 2:
        m = _train(cfg, dict(objective="binary", metric="binary_logloss"), Xs, ys, ws, cats, v)
        def predict(A):
            p = m.predict(A)
            return np.column_stack([1 - p, p])
    else:
        m = _train(cfg, dict(objective="multiclass", num_class=K, metric="multi_logloss"), Xs, ys, ws, cats, v)
        def predict(A):
            return m.predict(A)
    predict.rounds = m.best_iteration or cfg.rounds
    return predict


__all__ = ["Swap", "swaps_from_scan", "Noise", "fit_noise", "e_step", "init_resp", "blend", "mask_gate",
           "story_values", "LgbCfg", "fit_clean", "fit_gate", "replace"]
