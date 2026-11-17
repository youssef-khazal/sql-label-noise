"""Step 10: every setup scored on the original and on the corrected benchmark, side by side (no GPU).

    python scripts/fixed_summary.py

For each setup and half: correct / silent errors / visible errors with 95% bootstrap intervals, on the
original benchmark and on the corrected one (Arcwise-Plat-SQL; see docs/extension4_plan.md); the paired
comparison agent version 2 against the one-shot query on the corrected benchmark; and the frozen
abstention models scored on the corrected test answers. Writes results/summary_fixed.json.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["SQLAGENT_DATA"] = "fixed"
os.environ["SQLAGENT_TAG"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlagent.db import ROOT  # noqa: E402
from test_summary import ci, load, sign_test  # noqa: E402

SETUPS = ["baseline", "agent2", "baseline_coder", "agent2_coder", "baseline_think", "agent2_think",
          "baseline_nohint", "agent2_nohint", "baseline_think_nohint",
          "baseline_desc", "agent2_desc", "baseline_desc_nohint", "agent2_desc_nohint", "baseline_think_desc_nohint"]
KINDS = (("correct", ("correct",)), ("silent_errors", ("wrong",)), ("visible_errors", ("error", "no_answer")))


def shares(rs: dict, rng) -> dict:
    o = [r["outcome"] for r in rs.values()]
    return {"questions": len(o), **{k: {"share": round(sum(x in v for x in o) / len(o), 3), "ci95": ci([x in v for x in o], rng)}
                                    for k, v in KINDS}}


def main() -> None:
    rng = np.random.default_rng(0)
    out = {}
    for split in ("dev", "test"):
        res = {}
        for s in SETUPS:
            orig = {q: r for q, r in load(f"{s}_{split}.jsonl").items() if r["outcome"] != "unscorable"}
            fix = {q: r for q, r in load(f"{s}_fix_{split}.jsonl").items() if r["outcome"] != "unscorable"}
            if not orig or not fix:
                continue
            res[s] = {"original": shares(orig, rng), "corrected": shares(fix, rng)}
        a, b = ({q: r for q, r in load(f"{n}_fix_{split}.jsonl").items() if r["outcome"] != "unscorable"} for n in ("baseline", "agent2"))
        common = [q for q in a if q in b]
        fixed = sum(a[q]["outcome"] != "correct" and b[q]["outcome"] == "correct" for q in common)
        broken = sum(a[q]["outcome"] == "correct" and b[q]["outcome"] != "correct" for q in common)
        diff = [(b[q]["outcome"] == "correct") - (a[q]["outcome"] == "correct") for q in common]
        sil = [(b[q]["outcome"] == "wrong") - (a[q]["outcome"] == "wrong") for q in common]
        res["agent2_vs_baseline_corrected"] = {"fixed": fixed, "broken": broken, "gain_in_correct": round(float(np.mean(diff)), 3),
                                               "gain_ci95": ci(diff, rng), "sign_test_p": sign_test(fixed, broken),
                                               "change_in_silent_errors": round(float(np.mean(sil)), 3), "change_ci95": ci(sil, rng)}
        out[split] = res
    ab = {}
    for name in ("abstention_agent2_fix_fix_with_agent2_test.json", "abstention_agent2_think_fix_fix_with_agent2_test.json",
                 "abstention_agent2_think_fix_think_fix_with_agent2_think_think_test.json"):
        p = ROOT / "results" / name
        if p.exists():
            ab[name] = json.loads(p.read_text())
    out["abstention_corrected_test"] = ab
    (ROOT / "results" / "summary_fixed.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
