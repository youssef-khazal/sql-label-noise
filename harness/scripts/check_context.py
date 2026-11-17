"""Audit S8: do the prompts fit in the model's context window? (needs Ollama, about two minutes)

    python scripts/check_context.py

Asks Ollama to read the longest prompts without generating (num_predict=1) and prints how many tokens the
prompt took: the agent's system prompt with each of the largest schemas, with and without the data
dictionary. The runs used a window of 8,192 tokens (12,288 with the dictionary); with reasoning mode the
model may also write up to 6,000 tokens. Writes results/context_check.json.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sqlagent.db as db  # noqa: E402
from sqlagent.agent import MAX_STEPS, SYSTEM, SYSTEM_V2_EXTRA  # noqa: E402

out = []
for describe in (False, True):
    db.DESCRIBE = describe
    for name in db.DEV_DBS + db.TEST_DBS:
        system = SYSTEM.format(max_steps=MAX_STEPS, schema=db.schema_text(name)) + SYSTEM_V2_EXTRA
        body = {"model": os.environ.get("SQLAGENT_MODEL", "qwen3:8b"), "stream": False, "think": False,
                "options": {"num_ctx": 16384, "num_predict": 1},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": "Question: test\nHint: none"}]}
        req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        n = json.loads(urllib.request.urlopen(req, timeout=300).read()).get("prompt_eval_count")
        out.append({"database": name, "dictionary": describe, "prompt_tokens": n})
        print(f"{name:26s} dictionary={describe!s:5s} prompt tokens: {n}")
(Path(__file__).resolve().parents[1] / "results" / "context_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
