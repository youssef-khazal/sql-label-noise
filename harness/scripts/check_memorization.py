"""Do the models copy the benchmark's reference queries? A cheap sign of having seen BIRD in training.

    python scripts/check_memorization.py [--split test]

For every answer, the generated query is compared with the reference query after light normalisation
(lower case, spaces, quotes). Reported per setup: the share of queries identical to the reference, the
average similarity (0-1, character level), and the use of the reference's house style (aliases T1/T2,
CAST(... AS REAL), IIF). A model that memorised the benchmark copies the reference far more often than
the others, especially on questions it gets right. Writes results/memorization_<split>.json.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlagent.db import ROOT, questions  # noqa: E402

SETUPS = ["baseline", "baseline_coder", "baseline_think", "agent2", "agent2_coder", "agent2_think"]


def norm(sql: str) -> str:
    s = sql.lower().replace('"', "").replace("`", "").replace(";", " ")
    return re.sub(r"\s+", " ", s).strip()


def style(sql: str) -> dict:
    s = sql.lower()
    return {"t1_alias": bool(re.search(r"\bas t1\b", s)), "cast_real": "as real)" in s, "iif": "iif(" in s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    split = ap.parse_args().split
    gold = {q["question_id"]: q["SQL"] for q in questions(split)}
    gstyle = {k: sum(style(s)[k] for s in gold.values()) / len(gold) for k in ("t1_alias", "cast_real", "iif")}
    out = {"split": split, "reference_style": {k: round(v, 3) for k, v in gstyle.items()}, "setups": {}}
    for name in SETUPS:
        p = ROOT / "results" / f"{name}_{split}.jsonl"
        if not p.exists():
            continue
        rs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        rs = [r for r in rs if r["outcome"] != "unscorable" and r["sql"]]
        sims = [difflib.SequenceMatcher(None, norm(r["sql"]), norm(gold[r["question_id"]])).ratio() for r in rs]
        same = [norm(r["sql"]) == norm(gold[r["question_id"]]) for r in rs]
        right = [r["outcome"] == "correct" for r in rs]
        st = [style(r["sql"]) for r in rs]
        out["setups"][name] = {
            "queries": len(rs), "identical_to_reference": round(sum(same) / len(rs), 3),
            "mean_similarity": round(sum(sims) / len(rs), 3),
            "mean_similarity_when_correct": round(sum(s for s, c in zip(sims, right) if c) / max(sum(right), 1), 3),
            "similarity_above_0.9": round(sum(s > 0.9 for s in sims) / len(rs), 3),
            **{f"uses_{k}": round(sum(x[k] for x in st) / len(rs), 3) for k in ("t1_alias", "cast_real", "iif")}}
    (ROOT / "results" / f"memorization_{split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
