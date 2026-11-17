"""The one-shot method: the model sees the schema and the question and writes one query."""

from __future__ import annotations

import json

from .llm import chat, hint

PROMPT = """You write SQLite queries. Here is the database:

{schema}

Question: {question}
Hint: {evidence}

Write one SQLite query that answers the question. Return only the columns the question asks for.
Answer with JSON only: {{"sql": "<query>"}}"""


def ask(q: dict, schema: str, temperature: float = 0.0, seed: int = 0, call=chat) -> str:
    msg = [{"role": "user", "content": PROMPT.format(schema=schema, question=q["question"], evidence=hint(q))}]
    for attempt in range(2):   # a stuck or cut-off reply must not stop the run
        try:
            return str(json.loads(call(msg, num_ctx=8192, temperature=temperature, seed=seed)).get("sql", "")).strip()
        except Exception as e:
            if "refused" in str(e).lower():   # Ollama is not running: stop instead of saving empty answers
                raise RuntimeError("Ollama is not reachable: start it, then run the same command again") from e
            print(f"  model call failed ({type(e).__name__}), attempt {attempt + 1}")
    return ""
