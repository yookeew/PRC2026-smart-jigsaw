"""All full-size runs of Algorithm 2, in order, resumable.

    python research/swap_em/run_all.py --dry-run     # tests + what would run, no fits
    python research/swap_em/run_all.py               # several hours on AC power (13 EM jobs, 2 clean heads each, + the hand 2026 run)

A run is skipped only if it finished with exactly the current code (hash of em.py, run_dep.py and the
scanner), so results from before a merge or an edit are never mixed with new ones.
"""
import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DONE = ROOT / "cache" / "swap_em" / "done"
LOGS = ROOT / "logs" / "swap_em"
CODE = [HERE / "em.py", HERE / "run_dep.py", HERE.parent / "swap_scan" / "prc_scan.py", HERE.parent / "swap_scan" / "swapstats.py",
        HERE.parent / "swap_scan" / "ipw_bench.py"]
MONTHS = [f"2025-{m:02d}" for m in (2, 3, 4, 5, 6, 8, 9, 10, 11, 12)]
JOBS = {"holdout": ["--test", "2025-01", "2025-07", "--recon"], **{m: ["--test", m] for m in MONTHS},
        "2026": ["--test", "2026", "--recon"], "hand_2026": None}
HAND_CODE = [HERE / "hand_2026.py", ROOT / "src" / "models" / "fit.py", ROOT / "src" / "features" / "encode.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(JOBS))
    a = ap.parse_args()
    digest = lambda files: hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()[:12]  # noqa: E731
    subprocess.run([sys.executable, str(HERE / "tests" / "test_em.py")], check=True)
    DONE.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in a.only or JOBS:
        code = HAND_CODE if JOBS[name] is None else CODE
        h = digest(code)
        mark = DONE / name
        if mark.exists() and mark.read_text() == h:
            print(f"{name}: done with this code, skipping", flush=True)
            continue
        if a.dry_run:
            print(f"{name}: would run", flush=True)
            continue
        t = time.time()
        with open(LOGS / f"{name}.log", "w", encoding="utf-8") as fh:
            cmd = [str(HERE / "hand_2026.py")] if JOBS[name] is None else [str(HERE / "run_dep.py"), *JOBS[name]]
            rc = subprocess.run([sys.executable, "-u", *cmd], cwd=ROOT, stdout=fh, stderr=fh).returncode
        if rc:
            sys.exit(f"{name}: FAILED (exit {rc}), see {LOGS / (name + '.log')}")
        if digest(code) != h:
            sys.exit(f"{name}: the code changed while it ran; not marked as done. Start again.")
        mark.write_text(h)
        print(f"{name}: ok, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
