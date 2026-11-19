"""Training set D (plan section 3): all of BIRD Train with its original labels, except works_cycles (too
long) and the BIRD-Platinum held-out questions (never trained on by any model). Same prompt and answer
format as B and C. BIRD-Platinum's question_id is the position of the question in BIRD's train.json
(checked: 2,462 of 2,462 questions and queries match), so the held-out questions are removed by position.

    python scripts/build_full.py
Writes data/train_D_bird_full.jsonl (no query is run: D is the original labels as published).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prompt  # noqa: E402


def main() -> None:
    bird = json.load(open(ROOT / "data" / "raw" / "train" / "train.json", encoding="utf-8"))
    held = {int(r["question_id"]) for r in json.load(open(ROOT / "data" / "raw" / "bird_platinum" / "bird-verified-val.json", encoding="utf-8"))}
    schemas: dict[str, str] = {}
    n = 0
    with open(ROOT / "data" / "train_D_bird_full.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(bird):
            if i in held or r["db_id"] == "works_cycles":
                continue
            if r["db_id"] not in schemas:
                schemas[r["db_id"]] = prompt.schema_text(r["db_id"])
                print(f"  schema {r['db_id']} ({len(schemas)})", flush=True)
            f.write(json.dumps({"question_id": str(i), "db_id": r["db_id"], "platinum_split": "train",
                                "messages": [{"role": "user", "content": prompt.user_message(schemas[r["db_id"]], r["question"], r["evidence"])},
                                             {"role": "assistant", "content": prompt.target(r["SQL"])}]}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} examples written to data/train_D_bird_full.jsonl")


if __name__ == "__main__":
    main()
