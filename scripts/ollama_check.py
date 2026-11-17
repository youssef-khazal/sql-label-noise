"""Quick check that converted models work in Ollama through the harness: capabilities (the reasoning
switch must be accepted), one development question each, the answer parsed as the harness parses it,
and the answer run on the database. Uses the GPU briefly; run only when no training is running.

    python scripts/ollama_check.py qwen3-4b-a qwen3-4b-c1 qwen3-4b-b1
Log: logs/ollama_check.log.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness" / "src"))
LOG = open(ROOT / "logs" / "ollama_check.log", "a", encoding="utf-8")


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()


def main() -> None:
    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip())
    for model in sys.argv[1:]:
        show = subprocess.run(["ollama", "show", model], capture_output=True, text=True).stdout
        caps = show.split("Capabilities")[-1].split("Parameters")[0].split()
        log(f"{model}: capabilities {caps}")
        os.environ["SQLAGENT_MODEL"] = model
        import importlib
        import sqlagent.llm as llm
        import sqlagent.oneshot as oneshot
        importlib.reload(llm)
        importlib.reload(oneshot)
        from sqlagent.db import execute, questions, schema_text
        from sqlagent.scoring import outcome
        for q in questions("dev")[:3]:
            t = time.time()
            sql = oneshot.ask(q, schema_text(q["db_id"]))
            res = outcome(execute(q["db_id"], sql) if sql else {"ok": False, "error": "no query"},
                          execute(q["db_id"], q["SQL"], timeout=300))
            log(f"  q{q['question_id']} {time.time() - t:.1f} s {res}: {sql[:160]}")


if __name__ == "__main__":
    main()
