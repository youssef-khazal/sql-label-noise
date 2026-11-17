"""Turn a trained adapter (or the untrained base model, run name A) into an Ollama model.

    python scripts/to_ollama.py A C1 B1 ...

For each run: (1) on the processor (device_map="cpu"; the GPU may be
training; hiding the GPU with CUDA_VISIBLE_DEVICES crashes a torchao import check on Windows), load the original 16-bit
Qwen/Qwen3-4B, merge the LoRA adapter into it (nothing to merge for A) and save it as safetensors in
outputs/<run>/merged; (2) write a Modelfile that is configs/qwen3_8b.modelfile (the chat template and
sampling parameters of the qwen3:8b model the previous project used) with only the FROM line changed;
(3) convert to GGUF (16-bit) with llama.cpp's converter and quantise to Q4_K_M with llama-quantize
(the same format as qwen3:8b; tools set up by scripts/setup_llamacpp.py); (4) `ollama create
qwen3-4b-<run>` from that file. The 16-bit GGUF is deleted after quantisation (it can be rebuilt).
A, B and C therefore differ only by training. The name starts with "qwen3" so that the harness passes
the reasoning switch (off) exactly as before. Already created models are skipped.
Log: logs/to_ollama.log.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "Qwen/Qwen3-4B"
TEMPLATE_FROM = ROOT / "configs" / "qwen3_8b.modelfile"


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(ROOT / "logs" / "to_ollama.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def ollama_name(run: str) -> str:
    return f"qwen3-4b-{run.lower()}"


def exists(name: str) -> bool:
    out = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout
    return any(line.split()[0] in (name, f"{name}:latest") for line in out.splitlines()[1:] if line.strip())


def merge(run: str) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = ROOT / "outputs" / run / "merged"
    if (out / "config.json").exists():
        log(f"{run}: merged model already saved")
        return out
    t = time.time()
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cpu")
    tok = AutoTokenizer.from_pretrained(BASE)
    if run != "A":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / "outputs" / run / "adapter")).merge_and_unload()
    model.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    log(f"{run}: merged and saved in {time.time() - t:.0f} s")
    return out


def to_gguf(run: str, merged: Path) -> Path:
    tools = json.loads((ROOT / "tools" / "llama_cpp.json").read_text(encoding="utf-8"))
    q4 = ROOT / "outputs" / run / f"{run}-Q4_K_M.gguf"
    if q4.exists():
        return q4
    f16 = ROOT / "outputs" / run / f"{run}-f16.gguf"
    t = time.time()
    subprocess.check_call([sys.executable, str(Path(tools["source"]) / "convert_hf_to_gguf.py"), str(merged),
                           "--outtype", "f16", "--outfile", str(f16)])
    subprocess.check_call([tools["quantize"], str(f16), str(q4), "Q4_K_M"])
    f16.unlink()
    log(f"{run}: GGUF Q4_K_M written in {time.time() - t:.0f} s (llama.cpp {tools['tag']})")
    return q4


def main() -> None:
    (ROOT / "logs").mkdir(exist_ok=True)
    if not TEMPLATE_FROM.exists():
        sys.exit(f"missing {TEMPLATE_FROM}: run  ollama show qwen3:8b --modelfile > configs\\qwen3_8b.modelfile")
    lines = TEMPLATE_FROM.read_text(encoding="utf-8-sig").splitlines()
    froms = [i for i, l in enumerate(lines) if l.startswith("FROM ")]
    if len(froms) != 1:
        sys.exit(f"expected one FROM line in {TEMPLATE_FROM}, found {len(froms)}")
    for run in sys.argv[1:]:
        name = ollama_name(run)
        if exists(name):
            log(f"{run}: {name} already in Ollama, skipped")
            continue
        gguf = to_gguf(run, merge(run))
        mf = list(lines)
        mf[froms[0]] = f"FROM {gguf.as_posix()}"
        mf_path = ROOT / "outputs" / run / "Modelfile"
        mf_path.write_text("\n".join(mf) + "\n", encoding="utf-8")
        t = time.time()
        code = subprocess.call(["ollama", "create", name, "-f", str(mf_path)])
        log(f"{run}: ollama create {name} {'done' if code == 0 else f'FAILED (exit {code})'} in {time.time() - t:.0f} s")
        if code != 0:
            sys.exit(code)
    out = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout
    (ROOT / "logs" / "ollama_list.txt").write_text(out, encoding="utf-8")
    log("ollama list saved to logs/ollama_list.txt")


if __name__ == "__main__":
    main()
