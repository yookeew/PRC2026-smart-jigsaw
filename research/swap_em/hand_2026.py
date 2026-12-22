"""The hand-built comparator for the 2026 months: fit.py's own `lgb_mixed` run (holdout fit, then refit on all
2025 at 1.1x the holdout rounds, predict Jan + Jul 2026), on the same cache/features/ as the EM.

    python research/swap_em/hand_2026.py

Writes only to cache/swap_em/: hand_holdout_ev.parquet (+ .rounds.json) and hand_rank.parquet. fit.py's
submission and report writers are switched off for this process, so nothing lands in data/submissions/ or
reports/. The holdout file doubles as a freshness check of the cached lgb_mixed predictions score.py uses.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from models import fit as F  # noqa: E402

OUT = ROOT / "cache" / "swap_em"

if __name__ == "__main__":
    F._write_submission = lambda *a, **k: {}
    F._write_report = lambda *a, **k: None
    OUT.mkdir(parents=True, exist_ok=True)
    F.run(engine="lgb", target="mixed", name="swap_em_hand", submit=True,
          ev_out=OUT / "hand_holdout_ev.parquet", rank_out=OUT / "hand_rank.parquet")
