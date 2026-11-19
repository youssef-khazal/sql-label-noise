"""Supervised fine-tuning (QLoRA, Unsloth) of Qwen3-4B on one training set.

The prompt is the evaluation prompt in Qwen3's chat format with reasoning off (the same
"<think></think>" prefix the model sees at evaluation); the loss covers only the answer tokens.
Examples longer than --max-len tokens are dropped and counted (never cut, which would teach broken
answers). Everything is logged to logs/<run>.log and logs/<run>_summary.json.

Example (the 50-step test):
  python scripts/train_sft.py --data data/train_C_corrected.jsonl --run smoke_8192 --max-len 8192 --max-steps 50 --accum 4 --longest-first
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", default="unsloth/Qwen3-4B")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--max-steps", type=int, default=-1, help="-1 = full epochs")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--splits", default="train", help="BIRD-Platinum splits to train on (the plan keeps 'val' out)")
    ap.add_argument("--no-heldout", action="store_true", help="skip the loss on held-out questions")
    ap.add_argument("--save-steps", type=int, default=0,
                    help="save a checkpoint every N steps and resume from the last one if the run is restarted (0 = off)")
    ap.add_argument("--longest-first", action="store_true", help="memory test: put the longest examples first, no shuffling")
    ap.add_argument("--count-only", action="store_true", help="only count tokens, no training")
    a = ap.parse_args()

    (ROOT / "logs").mkdir(exist_ok=True)
    log_f = open(ROOT / "logs" / f"{a.run}.log", "a", encoding="utf-8")  # append: a resumed run keeps its history

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"Python {sys.version.split()[0]} at {sys.executable}")
    log("args " + json.dumps(vars(a)))
    random.seed(a.seed)

    import torch
    from unsloth import FastLanguageModel  # must come before transformers
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments
    from datasets import Dataset

    model, tok = FastLanguageModel.from_pretrained(a.base, max_seq_length=a.max_len, load_in_4bit=True)

    def encode(r: dict) -> dict:
        user, answer = r["messages"][0]["content"], r["messages"][1]["content"]
        prefix = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(prefix, add_special_tokens=False).input_ids
        a_ids = tok(answer + "<|im_end|>\n", add_special_tokens=False).input_ids
        return {"input_ids": p_ids + a_ids, "attention_mask": [1] * (len(p_ids) + len(a_ids)),
                "labels": [-100] * len(p_ids) + a_ids}

    rows = [json.loads(l) for l in open(ROOT / a.data, encoding="utf-8")]
    rows = [r for r in rows if r["platinum_split"] in a.splits.split(",")]
    examples, lengths, dropped = [], [], []
    for r in rows:
        e = encode(r)
        n = len(e["input_ids"])
        lengths.append(n)
        if n > a.max_len:
            dropped.append({"question_id": r["question_id"], "db_id": r["db_id"], "tokens": n})
            continue
        examples.append(e)

    # Held-out questions (BIRD-Platinum 'val', never trained on): loss against the original answers
    # and against the corrected answers, before training (the untrained model) and after each epoch.
    # Reported, never used for a choice.
    heldout = {}
    if not a.no_heldout and "val" not in a.splits.split(","):
        for key, f in (("heldout_original", "data/train_B_original.jsonl"), ("heldout_corrected", "data/train_C_corrected.jsonl")):
            ev = [encode(json.loads(l)) for l in open(ROOT / f, encoding="utf-8") if json.loads(l)["platinum_split"] == "val"]
            heldout[key] = Dataset.from_list([e for e in ev if len(e["input_ids"]) <= a.max_len])
        log("held-out sets: " + ", ".join(f"{k} {len(v)}" for k, v in heldout.items()))
    s = sorted(lengths)
    log(f"examples {len(rows)} | tokens median {s[len(s)//2]}, 90th pct {s[int(.9*len(s))]}, max {s[-1]}")
    for lim in (2048, 4096, 6144, 8192, 12288):
        log(f"  longer than {lim}: {sum(x > lim for x in lengths)}")
    by_db: dict[str, int] = {}
    for d in dropped:
        by_db[d["db_id"]] = by_db.get(d["db_id"], 0) + 1
    log(f"dropped (> {a.max_len}): {len(dropped)} {json.dumps(by_db)}")
    log(f"first example prompt ends with: {tok.decode(examples[0]['input_ids'][-40:])!r}")
    summary = {"args": vars(a), "n_rows": len(rows), "n_train": len(examples), "dropped": dropped,
               "tokens_total": sum(len(e["input_ids"]) for e in examples)}
    if a.count_only:
        json.dump(summary, open(ROOT / "logs" / f"{a.run}_summary.json", "w"), indent=1)
        log("count only: done")
        return

    model = FastLanguageModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=a.seed)

    class Progress(TrainerCallback):
        def __init__(self):
            self.t0 = time.time()

        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                peak = torch.cuda.max_memory_allocated() / 2**30
                log(f"step {state.global_step}/{state.max_steps} {json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in logs.items()})}"
                    f" | peak GPU {peak:.2f} GB | {time.time() - self.t0:.0f} s")

    out_dir = ROOT / "outputs" / a.run
    targs = TrainingArguments(
        output_dir=str(out_dir), per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum,
        num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=0.05, optim="adamw_8bit", weight_decay=0.0, bf16=True, logging_steps=5,
        save_strategy="steps" if a.save_steps else "no", save_steps=a.save_steps or 500, save_total_limit=1, seed=a.seed,
        eval_strategy="epoch" if heldout else "no", eval_on_start=bool(heldout), per_device_eval_batch_size=1, prediction_loss_only=True, data_seed=a.seed, report_to="none", dataloader_num_workers=0,
        )
    if a.longest_first:
        examples.sort(key=lambda e: -len(e["input_ids"]))
        Trainer._get_train_sampler = lambda self, *args, **kw: __import__("torch").utils.data.SequentialSampler(self.train_dataset)
        log(f"longest-first: first example has {len(examples[0]['input_ids'])} tokens")
    trainer = Trainer(model=model, args=targs, train_dataset=Dataset.from_list(examples), eval_dataset=heldout or None,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
                      callbacks=[Progress()])
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    resume = a.save_steps > 0 and any(out_dir.glob("checkpoint-*"))
    if resume:
        log("resuming from the last checkpoint in " + str(out_dir))
    res = trainer.train(resume_from_checkpoint=resume or None)
    secs = time.time() - t0
    summary |= {"train_seconds": round(secs), "final_loss": res.training_loss,
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "steps": trainer.state.global_step, "log_history": trainer.state.log_history}
    log(f"trained {trainer.state.global_step} steps in {secs/60:.1f} min, peak GPU {summary['peak_gpu_gb']} GB, loss {res.training_loss:.4f}")
    model.save_pretrained(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    json.dump(summary, open(ROOT / "logs" / f"{a.run}_summary.json", "w"), indent=1)
    log("saved adapter to " + str(out_dir / "adapter"))


if __name__ == "__main__":
    main()
