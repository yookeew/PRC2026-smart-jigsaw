"""run_dep.py --naive, keeping both clean heads, with an optional seed. run_dep.py itself is not edited, so
run_all.py's done markers (a hash of run_dep.py) stay valid.

    python research/swap_em/run_naive.py --test 2025-01 2025-07
    python research/swap_em/run_naive.py --test 2025-08
    python research/swap_em/run_naive.py --test 2025-01 2025-07 --seed 7

Naive = the EM's final full-size fit with no swaps: every row weight 1, no gates, same features (no echo
encodings), same LightGBM settings as the hand-built base. run_dep.py saves only the head each airport picks
on the early-stopping month; this wrapper also captures both heads' test predictions (head_values on the
test rows, clipped to [0, 140000]; flip falls back to direct where SCHED is missing), so the hand-built
pipeline's fixed head choice (flip at LIRF, direct elsewhere) can be applied afterwards.

Writes cache/swap_em/naive/{tag}_s{seed}.parquet (MVT_ID_mvt, clean, head, h_direct, h_flip) and
research/swap_em/out/naive/{tag}_s{seed}.json. Kept out of cache/swap_em/naive_*.parquet, so score.py
does not pick up partial or duplicate-seed runs.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import polars as pl  # noqa: E402

import run_dep as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast", action="store_true", help="small fit, for a smoke test only")
    a = ap.parse_args()

    stash = {}
    orig = R.head_values

    def capture(heads, X, off):
        v = orig(heads, X, off)
        stash["last"] = v          # the last call in main() is on the test rows (no --recon in naive mode)
        return v

    R.head_values = capture
    R.FULL = replace(R.FULL, seed=a.seed)
    sys.argv = ["run_dep.py", "--test", *a.test, "--naive", *(["--fast"] if a.fast else [])]
    R.main()

    year26 = a.test == ["2026"]
    tag = "2026" if year26 else "holdout" if set(a.test) == set(R.HOLDOUT_MONTHS) else a.test[0]
    tag += "_fast" if a.fast else ""
    src_p, src_j = R.PRED / f"naive_{tag}.parquet", R.OUT / f"naive_{tag}.json"
    df = pl.read_parquet(src_p)
    v = stash["last"]
    assert set(v) == {"direct", "flip"} and len(v["direct"]) == df.height, "head capture does not match the output"
    df = df.select("MVT_ID_mvt", "clean", "head").with_columns(h_direct=pl.Series(v["direct"]), h_flip=pl.Series(v["flip"]))
    chosen = pl.when(pl.col("head") == "flip").then(pl.col("h_flip")).otherwise(pl.col("h_direct"))
    assert df.select(((chosen - pl.col("clean")).abs().max())).item() < 1e-6, "captured heads disagree with run_dep's clean"
    (R.PRED / "naive").mkdir(exist_ok=True)
    (R.OUT / "naive").mkdir(exist_ok=True)
    df.write_parquet(R.PRED / "naive" / f"{tag}_s{a.seed}.parquet")
    shutil.move(src_j, R.OUT / "naive" / f"{tag}_s{a.seed}.json")
    src_p.unlink()
    print(f"-> {R.PRED / 'naive' / f'{tag}_s{a.seed}.parquet'}", flush=True)


if __name__ == "__main__":
    main()
