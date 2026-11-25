"""Train the six models of the plan one after the other: C1, B1, C2, B2, C3, B3 (alternating, so that a
night that ends early still leaves complete B/C pairs). A run whose adapter already exists is skipped,
so the same command continues after an interruption. A run that fails is logged and the next one starts.

Seeds (docs/plan.md): run 1 = 3407, run 2 = 1, run 3 = 2. Progress: logs/train_all.log; each run:
logs/<run>.log and logs/<run>_summary.json; adapters in outputs/<run>/adapter.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {1: 3407, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
DATA = {"B": "data/train_B_original.jsonl", "C": "data/train_C_corrected.jsonl", "E": "data/train_E_correctness.jsonl"}
ORDER = [("C", 1), ("B", 1), ("C", 2), ("B", 2), ("C", 3), ("B", 3),
         # extension 2 (docs/extension2_plan.md): control arm E, then three more runs of B and C
         ("E", 1), ("E", 2), ("E", 3), ("B", 4), ("C", 4), ("B", 5), ("C", 5), ("B", 6), ("C", 6)]


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    with open(ROOT / "logs" / "train_all.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    only = sys.argv[1:]  # optional: run names to restrict to, e.g. C1 B1
    for arm, k in ORDER:
        run = f"{arm}{k}"
        if only and run not in only:
            continue
        if (ROOT / "outputs" / run / "adapter" / "adapter_config.json").exists():
            log(f"{run}: adapter exists, skipped")
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / "train_sft.py"), "--data", DATA[arm], "--run", run,
               "--seed", str(SEEDS[k]), "--save-steps", "50"]   # resumable after an interruption (same result)
        log(f"{run}: start (seed {SEEDS[k]})")
        t = time.time()
        code = subprocess.call(cmd, cwd=ROOT)
        log(f"{run}: {'done' if code == 0 else f'FAILED (exit {code})'} after {(time.time() - t) / 3600:.2f} h")
    log("all runs finished")


if __name__ == "__main__":
    main()
