"""Step 6: the stronger setups next to the main ones, with uncertainty (no GPU).

    python scripts/variants_summary.py

For both halves of the benchmark and every setup (main one-shot baseline, main agent version 2, the
code model one-shot and as agent, reasoning mode one-shot): shares of correct / silently wrong / failed
answers with 95% bootstrap intervals, the median time per question, and the paired comparison with the
main one-shot baseline (questions fixed and broken, gain with interval, exact sign test). For the two
agents, the same comparison with the one-shot run of their own model.
Writes results/summary_variants.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.db import ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_summary import ci, load, sign_test  # noqa: E402

SETUPS = ["baseline", "agent2", "baseline_coder", "agent2_coder", "baseline_think", "agent2_think",
          "baseline_nohint", "agent2_nohint", "baseline_think_nohint",
          "baseline_desc", "agent2_desc", "baseline_desc_nohint", "agent2_desc_nohint", "baseline_think_desc_nohint"]
KINDS = (("correct", "correct"), ("silent_errors", "wrong"), ("visible_errors", "error"))


def moves(a: dict, b: dict, common: list) -> dict:
    """How many questions went from each outcome (first run) to each outcome (second run)."""
    names = {"correct": "correct", "wrong": "silent", "error": "failed", "no_answer": "no_answer"}
    out: dict = {}
    for q in common:
        k = f"{names[a[q]['outcome']]}_to_{names[b[q]['outcome']]}"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def main() -> None:
    rng = np.random.default_rng(0)
    out = {}
    for split in ("dev", "test"):
        runs = {s: {q: r for q, r in load(f"{s}_{split}.jsonl").items() if r["outcome"] != "unscorable"} for s in SETUPS}
        res = {}
        for s, rs in runs.items():
            if not rs:
                continue
            o = [r["outcome"] for r in rs.values()]
            secs = [r["seconds"] for r in rs.values() if r.get("seconds") is not None]
            res[s] = {"questions": len(o),
                      **{k: {"share": round(o.count(v) / len(o), 3), "ci95": ci([x == v for x in o], rng)} for k, v in KINDS},
                      "median_seconds": round(float(np.median(secs)), 1) if secs else None}
            if s != "baseline":
                base = runs["baseline"]
                common = [q for q in base if q in rs]
                fixed = sum(base[q]["outcome"] != "correct" and rs[q]["outcome"] == "correct" for q in common)
                broken = sum(base[q]["outcome"] == "correct" and rs[q]["outcome"] != "correct" for q in common)
                diff = [(rs[q]["outcome"] == "correct") - (base[q]["outcome"] == "correct") for q in common]
                sil = [(rs[q]["outcome"] == "wrong") - (base[q]["outcome"] == "wrong") for q in common]
                res[s]["vs_main_baseline"] = {"fixed": fixed, "broken": broken,
                                              "gain_in_correct": round(float(np.mean(diff)), 3), "gain_ci95": ci(diff, rng),
                                              "sign_test_p": sign_test(fixed, broken),
                                              "change_in_silent_errors": round(float(np.mean(sil)), 3), "change_ci95": ci(sil, rng)}
        for one, ag in (("baseline", "agent2"), ("baseline_coder", "agent2_coder"), ("baseline_think", "agent2_think")):   # tools against no tools, same model
            a, b = runs[one], runs[ag]
            common = [q for q in a if q in b]
            if not b or not common:
                continue
            fixed = sum(a[q]["outcome"] != "correct" and b[q]["outcome"] == "correct" for q in common)
            broken = sum(a[q]["outcome"] == "correct" and b[q]["outcome"] != "correct" for q in common)
            diff = [(b[q]["outcome"] == "correct") - (a[q]["outcome"] == "correct") for q in common]
            sil = [(b[q]["outcome"] == "wrong") - (a[q]["outcome"] == "wrong") for q in common]
            res[ag]["vs_own_one_shot"] = {"fixed": fixed, "broken": broken,
                                          "gain_in_correct": round(float(np.mean(diff)), 3), "gain_ci95": ci(diff, rng),
                                          "sign_test_p": sign_test(fixed, broken),
                                          "change_in_silent_errors": round(float(np.mean(sil)), 3), "change_ci95": ci(sil, rng),
                                          "moves": moves(a, b, common)}
        for s in [x for x in res if x.endswith("_nohint") and x[:-len("_nohint")] in res]:   # the same setup with and without the hint
            a, b = runs[s[:-len("_nohint")]], runs[s]
            common = [q for q in a if q in b]
            fixed = sum(a[q]["outcome"] != "correct" and b[q]["outcome"] == "correct" for q in common)
            broken = sum(a[q]["outcome"] == "correct" and b[q]["outcome"] != "correct" for q in common)
            diff = [(b[q]["outcome"] == "correct") - (a[q]["outcome"] == "correct") for q in common]
            sil = [(b[q]["outcome"] == "wrong") - (a[q]["outcome"] == "wrong") for q in common]
            res[s]["vs_with_hint"] = {"fixed": fixed, "broken": broken, "gain_in_correct": round(float(np.mean(diff)), 3),
                                      "gain_ci95": ci(diff, rng), "sign_test_p": sign_test(fixed, broken),
                                      "change_in_silent_errors": round(float(np.mean(sil)), 3), "change_ci95": ci(sil, rng),
                                      "moves": moves(a, b, common)}
        for s in [x for x in res if "_desc" in x]:   # the same setup with and without the data dictionary
            a, b = runs[s.replace("_desc", "")], runs[s]
            common = [q for q in a if q in b]
            diff = [(b[q]["outcome"] == "correct") - (a[q]["outcome"] == "correct") for q in common]
            sil = [(b[q]["outcome"] == "wrong") - (a[q]["outcome"] == "wrong") for q in common]
            res[s]["vs_without_dictionary"] = {"gain_in_correct": round(float(np.mean(diff)), 3), "gain_ci95": ci(diff, rng),
                                               "change_in_silent_errors": round(float(np.mean(sil)), 3), "change_ci95": ci(sil, rng),
                                               "moves": moves(a, b, common)}
        for s in ("baseline_coder", "baseline_think"):
            if s in res:
                res[s]["vs_main_baseline"]["moves"] = moves(runs["baseline"], runs[s], [q for q in runs["baseline"] if q in runs[s]])
        out[split] = res
    (ROOT / "results" / "summary_variants.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
