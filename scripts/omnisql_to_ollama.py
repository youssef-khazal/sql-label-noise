"""Reference model OmniSQL-7B (Li et al., arXiv 2503.02240, VLDB 2025; Apache-2.0; weights
seeklhy/OmniSQL-7B on Hugging Face) as an Ollama model, in the same Q4_K_M format as every other model:
download the 16-bit weights, convert and quantise with llama.cpp (tools from setup_llamacpp.py), and use
the chat template and parameters of the qwen2.5-coder:7b model already in Ollama (OmniSQL is a Qwen2.5-Coder
fine-tune). Its name does not start with "qwen3", so the harness sends no reasoning switch.
OmniSQL was trained to reason and then give SQL in a code block; the harness asks for JSON, so its scores
here are a lower bound for it (plan section 5.6).

    python scripts/omnisql_to_ollama.py
Needs configs/qwen25coder_7b.modelfile:  ollama show qwen2.5-coder:7b --modelfile > that file.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import to_ollama  # noqa: E402

RUN, NAME, REPO = "omnisql", "omnisql-7b", "seeklhy/OmniSQL-7B"


def main() -> None:
    from huggingface_hub import snapshot_download
    merged = ROOT / "outputs" / RUN / "merged"
    if not (merged / "config.json").exists():
        snapshot_download(REPO, local_dir=str(merged), allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        to_ollama.log(f"{RUN}: downloaded {REPO}")
    if to_ollama.exists(NAME):
        to_ollama.log(f"{RUN}: {NAME} already in Ollama")
        return
    gguf = to_ollama.to_gguf(RUN, merged)
    lines = (ROOT / "configs" / "qwen25coder_7b.modelfile").read_text(encoding="utf-8-sig").splitlines()
    froms = [i for i, l in enumerate(lines) if l.startswith("FROM ")]
    lines[froms[0]] = f"FROM {gguf.as_posix()}"
    mf = ROOT / "outputs" / RUN / "Modelfile"
    mf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code = subprocess.call(["ollama", "create", NAME, "-f", str(mf)])
    to_ollama.log(f"{RUN}: ollama create {NAME} {'done' if code == 0 else f'FAILED (exit {code})'}")


if __name__ == "__main__":
    main()
