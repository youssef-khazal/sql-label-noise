"""Conversion check: answer the development questions with the model as it was trained (Unsloth, 4-bit
base, adapter attached, no merge, no GGUF, no Ollama) and compare with the Ollama model's stored answers
(harness/results/baseline_<run>_dev.jsonl). Same prompt (the harness's oneshot.ask), greedy decoding.
Differences are expected from quantisation (4-bit bitsandbytes vs GGUF Q4_K_M) and from Ollama's JSON
mode; a conversion error would show as a large gap in accuracy or very low agreement.

    python scripts/hf_check.py A C1
Writes harness/results/hfcheck_<run>_dev.jsonl (resumable) and logs/hf_check.log (summary).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness" / "src"))


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(ROOT / "logs" / "hf_check.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def main() -> None:
    if len(sys.argv) > 2:   # one process per model, so that each one's GPU memory is fully released
        import subprocess
        for run in sys.argv[1:]:
            subprocess.call([sys.executable, __file__, run])
        return
    from unsloth import FastLanguageModel
    from sqlagent.db import execute, questions, schema_text
    from sqlagent.oneshot import ask
    from sqlagent.scoring import outcome

    for run in sys.argv[1:]:
        src = "unsloth/Qwen3-4B" if run == "A" else str(ROOT / "outputs" / run / "adapter")
        model, tok = FastLanguageModel.from_pretrained(src, max_seq_length=8192, load_in_4bit=True)
        FastLanguageModel.for_inference(model)

        def call(msg, num_ctx=8192, temperature=0.0, seed=0, **kw):
            ids = tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=False,
                                          return_tensors="pt").to("cuda")
            out = model.generate(input_ids=ids, max_new_tokens=700, do_sample=False)
            return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

        path = ROOT / "harness" / "results" / f"hfcheck_{run.lower()}_dev.jsonl"
        done = {json.loads(l)["question_id"]: json.loads(l) for l in open(path, encoding="utf-8")} if path.exists() else {}
        qs = questions("dev")
        t0 = time.time()
        with open(path, "a", encoding="utf-8") as f:
            for i, q in enumerate(qs):
                if q["question_id"] in done:
                    continue
                sql = ask(q, schema_text(q["db_id"]), call=call)
                gold = execute(q["db_id"], q["SQL"], timeout=300)
                pred = execute(q["db_id"], sql) if sql else {"ok": False, "error": "no query returned"}
                r = {"question_id": q["question_id"], "sql": sql, "outcome": outcome(pred, gold)}
                done[q["question_id"]] = r
                f.write(json.dumps(r) + "\n")
                f.flush()
                if i % 25 == 0:
                    print(f"  {run} [{i + 1}/{len(qs)}] {time.time() - t0:.0f} s", flush=True)
        ol = {json.loads(l)["question_id"]: json.loads(l) for l in open(ROOT / "harness" / "results" / f"baseline_{run.lower()}_dev.jsonl", encoding="utf-8")}
        ids = [q["question_id"] for q in qs]
        norm = lambda s: " ".join((s or "").split()).rstrip(";").lower()
        hf_c, ol_c = Counter(done[i]["outcome"] for i in ids), Counter(ol[i]["outcome"] for i in ids)
        log(f"{time.strftime('%Y-%m-%d %H:%M')} {run}: training-time model {dict(hf_c)} | Ollama {dict(ol_c)} | "
            f"same outcome {sum(done[i]['outcome'] == ol[i]['outcome'] for i in ids)}/{len(ids)} | "
            f"identical query {sum(norm(done[i]['sql']) == norm(ol[i]['sql']) for i in ids)}/{len(ids)}")
        del model
        import torch
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
