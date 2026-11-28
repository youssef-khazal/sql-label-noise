"""Download llama.cpp (one release, recorded) into tools/: its Python converter (safetensors -> GGUF)
and its Windows CPU binaries (llama-quantize). Used by to_ollama.py to produce Q4_K_M GGUF files, the
same format as the qwen3:8b model of the previous project (Ollama's own importer no longer offers
Q4_K_M from safetensors). Also installs the converter's `gguf` package (from the same release).

    python scripts/setup_llamacpp.py            # b12466, the release used for every model here
    python scripts/setup_llamacpp.py --latest   # newest release with Windows CPU binaries
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
PINNED = "b12466"  # release used for every conversion in this project (logs/llama_cpp_version.txt)


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "sql-label-noise"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def main() -> None:
    TOOLS.mkdir(exist_ok=True)
    # The newest release that ships Windows CPU binaries (some releases have none); converter and
    # binaries are taken from that same release so that they match.
    if "--latest" in sys.argv[1:]:
        releases = json.loads(get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=40"))
    else:
        releases = [json.loads(get(f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{PINNED}"))]
    pattern = re.compile(r"win.*(cpu.*x64|x64.*cpu).*\.zip$", re.I)
    rel = asset = None
    for r in releases:
        hits = [a for a in r.get("assets", []) if pattern.search(a["name"])]
        if hits:
            rel, asset = r, hits[0]
            break
    if rel is None:
        print("no release with Windows CPU binaries; asset names of the newest releases:")
        for r in releases[:3]:
            print(r["tag_name"], [a["name"] for a in r.get("assets", [])])
        sys.exit(1)
    tag = rel["tag_name"]
    print(f"using llama.cpp {tag} ({rel.get('published_at', '')}), binaries {asset['name']}", flush=True)
    src, bins = TOOLS / f"llama.cpp-{tag}", TOOLS / f"llama-bin-{tag}"
    if not (src / "convert_hf_to_gguf.py").exists():
        print(f"downloading llama.cpp source {tag}", flush=True)
        z = zipfile.ZipFile(io.BytesIO(get(f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.zip")))
        top = z.namelist()[0].split("/")[0]
        z.extractall(TOOLS)
        (TOOLS / top).rename(src)
    if not any(bins.rglob("llama-quantize.exe")):
        print(f"downloading {asset['name']}", flush=True)
        zipfile.ZipFile(io.BytesIO(get(asset["browser_download_url"]))).extractall(bins)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps", "-q", str(src / "gguf-py")])
    quant = next(bins.rglob("llama-quantize.exe"))
    info = {"tag": tag, "source": str(src), "quantize": str(quant)}
    (TOOLS / "llama_cpp.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (ROOT / "logs" / "llama_cpp_version.txt").write_text(f"llama.cpp {tag} (source zip; binaries {asset['name']})\n", encoding="utf-8")
    print("ready:", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
