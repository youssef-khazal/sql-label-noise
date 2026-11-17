"""Download llama.cpp (one release, recorded) into tools/: its Python converter (safetensors -> GGUF)
and its Windows CPU binaries (llama-quantize). Used by to_ollama.py to produce Q4_K_M GGUF files, the
same format as the qwen3:8b model of the previous project (Ollama's own importer no longer offers
Q4_K_M from safetensors). Also installs the converter's `gguf` package (from the same release).

    python scripts/setup_llamacpp.py
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "sql-label-noise"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def main() -> None:
    TOOLS.mkdir(exist_ok=True)
    rel = json.loads(get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"))
    tag = rel["tag_name"]
    src, bins = TOOLS / f"llama.cpp-{tag}", TOOLS / f"llama-bin-{tag}"
    if not (src / "convert_hf_to_gguf.py").exists():
        print(f"downloading llama.cpp source {tag}", flush=True)
        z = zipfile.ZipFile(io.BytesIO(get(f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.zip")))
        top = z.namelist()[0].split("/")[0]
        z.extractall(TOOLS)
        (TOOLS / top).rename(src)
    if not any(bins.rglob("llama-quantize.exe")):
        asset = next(a for a in rel["assets"] if a["name"].endswith("bin-win-cpu-x64.zip"))
        print(f"downloading {asset['name']}", flush=True)
        zipfile.ZipFile(io.BytesIO(get(asset["browser_download_url"]))).extractall(bins)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps", "-q", str(src / "gguf-py")])
    quant = next(bins.rglob("llama-quantize.exe"))
    info = {"tag": tag, "source": str(src), "quantize": str(quant)}
    (TOOLS / "llama_cpp.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (ROOT / "logs" / "llama_cpp_version.txt").write_text(f"llama.cpp {tag} (source zip and bin-win-cpu-x64 release)\n", encoding="utf-8")
    print("ready:", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
