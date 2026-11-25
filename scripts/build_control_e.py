"""Control arm E (audit S1, docs/extension2_plan.md): separates the correctness of the labels from their style.
E = set B (original triples), except on the questions where the original and corrected queries give different
results (739 in the training part): there, the corrected triple. So E and B differ only where the corrected
label changes the answer's result; on the 353 style-only rewrites (same result) and every unchanged question,
E keeps the original. Same questions, same order, same prompt as B and C.

    python scripts/build_control_e.py
Writes data/train_E_correctness.jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    L = {x["question_id"]: x for x in map(json.loads, open(ROOT / "data" / "labels_check.jsonl", encoding="utf-8"))}
    C = {json.loads(l)["question_id"]: l for l in open(ROOT / "data" / "train_C_corrected.jsonl", encoding="utf-8")}
    n = changed = 0
    with open(ROOT / "data" / "train_E_correctness.jsonl", "w", encoding="utf-8") as f:
        for line in open(ROOT / "data" / "train_B_original.jsonl", encoding="utf-8"):
            b = json.loads(line)
            x = L[b["question_id"]]
            differs = x["B_run"].get("result_hash") != x["C_run"].get("result_hash")
            f.write(C[b["question_id"]] if differs else line)
            n += 1
            changed += differs and b["platinum_split"] == "train" and b["db_id"] != "works_cycles"
    print(f"{n} rows written; corrected triples used for {changed} training questions (result differs)")


if __name__ == "__main__":
    main()
