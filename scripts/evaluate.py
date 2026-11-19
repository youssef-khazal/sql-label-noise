"""Evaluate Ollama models with the previous project's harness (harness/, unchanged), one-shot setup.

    python scripts/evaluate.py --split dev A C1 B1          # models by run name (Ollama qwen3-4b-<run>)
    python scripts/evaluate.py --split dev --ollama qwen3:4b --tag _official4b   # any Ollama model

For each model, on the original answer key and then on the corrected one (Arcwise-Plat-SQL):
  run_baseline.py (one-shot answer), run_samples.py (5 attempts at temperature 0.7),
  run_judge.py (the model's verdict on its answer), extract_features.py, and on the development
  databases fit_abstention.py (checker and thresholds), or on the test databases fit_abstention.py --apply.
Between the two keys, the harness's own prepare_fixed.py carries stored answers over for questions whose
text is unchanged (its lists of runs are set here, its code is not changed), exactly as the previous
project did; only reworded questions are answered again.
Result files: harness/results/<step>_<run>[_fix]_<split>...; progress: logs/evaluate_<split>.log.
Every harness script is resumable, so the same command continues after an interruption.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "harness"


def log(split: str, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(ROOT / "logs" / f"evaluate_{split}.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(split: str, env: dict, *args: str) -> None:
    t = time.time()
    code = subprocess.call([sys.executable, *args], cwd=H, env=env)
    log(split, f"    {' '.join(args)} -> {'ok' if code == 0 else f'FAILED (exit {code})'} in {(time.time() - t) / 60:.1f} min")
    if code != 0:
        raise RuntimeError(args)


def carry_over_agent(tag: str) -> None:
    """prepare_fixed.py (unchanged) for the agent's answers only."""
    sys.path.insert(0, str(H / "scripts"))
    sys.path.insert(0, str(H / "src"))
    import prepare_fixed
    prepare_fixed.ANSWERS = [(f"agent2{tag}", f"agent2{tag}_fix", True)]
    prepare_fixed.SAMPLES = []
    prepare_fixed.JUDGES = []
    prepare_fixed.main()


def evaluate_agent(model: str, tag: str, split: str) -> None:
    """Agent version 2 of the previous project (secondary measure, plan section 4), both keys."""
    for key in ("original", "fixed"):
        env = dict(os.environ, SQLAGENT_MODEL=model, SQLAGENT_TAG=tag, SQLAGENT_DATA=key)
        log(split, f"  {model}, agent v2, {key} key")
        if key == "fixed":
            carry_over_agent(tag)
        step(split, env, "scripts/run_agent.py", "--version", "2", "--split", split)


def carry_over(tag: str) -> None:
    """The harness's prepare_fixed.py with this model's run names (code unchanged) for answers and
    attempts. Its judge step maps judge files to answer files through a fixed dictionary of the previous
    project's runs, so the same rule is applied here for the verdicts: a verdict is kept for a question
    whose wording and hint are unchanged, and compared with the outcome of the carried-over answer on the
    corrected key (only answers that ran, as in prepare_fixed.py)."""
    import json
    sys.path.insert(0, str(H / "scripts"))
    sys.path.insert(0, str(H / "src"))
    import prepare_fixed
    from sqlagent.db import questions
    prepare_fixed.ANSWERS = [(f"baseline{tag}", f"baseline{tag}_fix", True)]
    prepare_fixed.SAMPLES = [(f"samples{tag}", f"samples{tag}_fix")]
    prepare_fixed.JUDGES = []
    prepare_fixed.main()
    res = H / "results"
    for split in ("dev", "test"):
        sp = res / f"judge_baseline{tag}{tag}_{split}.jsonl"
        dp = res / f"judge_baseline{tag}_fix{tag}_fix_{split}.jsonl"
        fp = res / f"baseline{tag}_fix_{split}.jsonl"
        if not sp.exists() or dp.exists() or not fp.exists():
            continue
        orig = {q["question_id"]: q for q in questions(split, fixed=False)}
        fixed = {q["question_id"]: q for q in questions(split, fixed=True)}
        w = prepare_fixed.w
        keep = {i for i in orig if w(orig[i]["question"]) == w(fixed[i]["question"])
                and w(orig[i]["evidence"]) == w(fixed[i]["evidence"])}
        fx = {json.loads(l)["question_id"]: json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines()}
        out = []
        for line in sp.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            qid = r["question_id"]
            if qid in keep and qid in fx and fx[qid]["outcome"] in ("correct", "wrong"):
                out.append(dict(r, outcome=fx[qid]["outcome"], carried_over=True))
        dp.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
        print(f"judge_baseline{tag}_fix{tag}_fix_{split}: {len(out)} verdicts carried over")


def evaluate(model: str, tag: str, split: str) -> None:
    for key in ("original", "fixed"):
        env = dict(os.environ, SQLAGENT_MODEL=model, SQLAGENT_TAG=tag, SQLAGENT_DATA=key)
        full = tag + ("_fix" if key == "fixed" else "")
        log(split, f"  {model}, {key} key (files *{full}_{split}*)")
        if key == "fixed":   # files already carried over are skipped by prepare_fixed itself
            carry_over(tag)
            log(split, "    stored answers carried over to the corrected key (unchanged text only)")
        step(split, env, "scripts/run_baseline.py", "--split", split)
        step(split, env, "scripts/run_samples.py", "--split", split)
        step(split, env, "scripts/run_judge.py", "--source", f"baseline{full}", "--split", split)
        step(split, env, "scripts/extract_features.py", "--split", split, "--sources", f"baseline{full}")
        if split == "dev":
            step(split, env, "scripts/fit_abstention.py", "--source", f"baseline{full}")
        else:
            step(split, env, "scripts/fit_abstention.py", "--source", f"baseline{full}", "--apply")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--ollama", help="evaluate this Ollama model instead of run names")
    ap.add_argument("--tag", help="with --ollama: tag for the result files")
    ap.add_argument("--agent", action="store_true", help="run agent version 2 instead of the one-shot pipeline")
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    jobs = [(a.ollama, a.tag)] if a.ollama else [(f"qwen3-4b-{r.lower()}", f"_{r.lower()}") for r in a.runs]
    for model, tag in jobs:
        t = time.time()
        log(a.split, f"{model}: start")
        try:
            (evaluate_agent if a.agent else evaluate)(model, tag, a.split)
            log(a.split, f"{model}: done in {(time.time() - t) / 3600:.2f} h")
        except Exception as e:  # noqa: BLE001  (one model's failure must not stop the others)
            log(a.split, f"{model}: STOPPED ({type(e).__name__}: {str(e)[:200]}); the next model starts")
    log(a.split, "all models finished")


if __name__ == "__main__":
    main()
