"""Minimal client for a local model served by Ollama.

The model and its reasoning mode can be changed without touching the code, for the variants of step 6:
  SQLAGENT_MODEL  Ollama model name (default qwen3:8b)
  SQLAGENT_THINK  1 = reasoning mode on (Qwen3 only; default off)
  SQLAGENT_TAG    text added to the names of the result files, so variants never overwrite the main runs
  SQLAGENT_DATA   fixed = questions and reference queries from the corrected file (adds "_fix" to the tag)
  SQLAGENT_NOHINT 1 = the benchmark's hint is withheld from the model (default: given)
  SQLAGENT_DESCRIBE 1 = the schema carries BIRD's data dictionary (see db.schema_text); the context
                  window is then raised to 12,288 tokens so that long schemas are never cut
"""

from __future__ import annotations

import json
import os
import urllib.request

OLLAMA = "http://localhost:11434/api/chat"
MODEL = os.environ.get("SQLAGENT_MODEL", "qwen3:8b")
THINK = os.environ.get("SQLAGENT_THINK", "0") == "1"
TAG = os.environ.get("SQLAGENT_TAG", "")
if os.environ.get("SQLAGENT_DATA", "original") == "fixed":   # runs on the corrected benchmark never mix with the others
    TAG += "_fix"
NOHINT = os.environ.get("SQLAGENT_NOHINT", "0") == "1"
DESCRIBE = os.environ.get("SQLAGENT_DESCRIBE", "0") == "1"


def hint(q: dict) -> str:
    """The hint shown to the model: the benchmark's, or none when it is withheld."""
    return "none" if NOHINT else (q["evidence"] or "none")


def chat(messages: list[dict], think: bool = False, json_format: bool = True, num_ctx: int = 8192,
         temperature: float = 0.0, seed: int = 0, timeout: int = 180, num_predict: int = 700) -> str:
    think = think or THINK
    if DESCRIBE:
        num_ctx = max(num_ctx, 12288)
    if think:   # the reasoning comes before the answer and counts in the token budget
        num_predict, timeout = max(num_predict, 6000), max(timeout, 900)
    body = {"model": MODEL, "stream": False,
            "options": {"temperature": temperature, "num_ctx": num_ctx, "seed": seed, "num_predict": num_predict},
            "messages": messages}
    if MODEL.startswith("qwen3"):   # only Qwen3 models understand the reasoning switch
        body["think"] = think
    if json_format:
        body["format"] = "json"
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["message"]["content"]
