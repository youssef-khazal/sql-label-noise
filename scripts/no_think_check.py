"""Audit S2 (docs/extension2_plan.md): at evaluation, Ollama's qwen3 template appends " /no_think" to the last
user message (reasoning off); training had the empty <think></think> block but not that suffix. This builds a
variant of each given model whose template drops the " /think" / " /no_think" lines (everything else unchanged),
and answers the test questions once (one-shot, original key) with it, for comparison with the stored answers.

    python scripts/no_think_check.py B1 C1
Writes harness/results/baseline_<run>nnt_test.jsonl and logs/no_think_check.log.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "harness"


def log(msg):
    print(msg, flush=True)
    with open(ROOT / "logs" / "no_think_check.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def main():
    for run in sys.argv[1:]:
        mf = (ROOT / "outputs" / run / "Modelfile").read_text(encoding="utf-8").splitlines()
        kept = [l for l in mf if l.strip() not in ('{{- " "}}/think', '{{- " "}}/no_think')]
        log(f"{run}: removed {len(mf) - len(kept)} template lines")
        p = ROOT / "outputs" / run / "Modelfile_nnt"
        p.write_text("\n".join(kept) + "\n", encoding="utf-8")
        name = f"qwen3-4b-{run.lower()}-nnt"
        subprocess.check_call(["ollama", "create", name, "-f", str(p)])
        env = dict(os.environ, SQLAGENT_MODEL=name, SQLAGENT_TAG=f"_{run.lower()}nnt", SQLAGENT_DATA="original")
        t = time.time()
        subprocess.call([sys.executable, "scripts/run_baseline.py", "--split", "test"], cwd=H, env=env)
        new = {json.loads(l)["question_id"]: json.loads(l) for l in open(H / "results" / f"baseline_{run.lower()}nnt_test.jsonl")}
        old = {json.loads(l)["question_id"]: json.loads(l) for l in open(H / "results" / f"baseline_{run.lower()}_test.jsonl")}
        ids = [i for i in old if old[i]["outcome"] != "unscorable" and i in new]
        c_new, c_old = Counter(new[i]["outcome"] for i in ids), Counter(old[i]["outcome"] for i in ids)
        same = sum(new[i]["sql"] == old[i]["sql"] for i in ids)
        log(f"{time.strftime('%Y-%m-%d %H:%M')} {run}: with /no_think {dict(c_old)} | without {dict(c_new)} | identical query {same}/{len(ids)} | {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
