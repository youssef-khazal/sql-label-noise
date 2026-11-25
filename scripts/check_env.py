"""Environment check for the fine-tuning project: GPU, PyTorch, Unsloth, and loading Qwen3-4B in 4-bit."""
import os
import sys
import time

# Everything printed is also saved to logs/check_env.log, so the result can be read from the log.
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "logs"), exist_ok=True)
_log = open(os.path.join(os.path.dirname(__file__), "..", "logs", "check_env.log"), "w", encoding="utf-8")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for st in self.streams:
            st.write(text)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


sys.stdout = _Tee(sys.__stdout__, _log)
sys.stderr = _Tee(sys.__stderr__, _log)
print("Python", sys.version.split()[0], "at", sys.executable)

import torch  # noqa: E402

print("PyTorch", torch.__version__, "| CUDA build", torch.version.cuda)
print("GPU visible:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("STOP: PyTorch cannot see the GPU.")
print("GPU:", torch.cuda.get_device_name(0))
free, total = torch.cuda.mem_get_info()
print(f"GPU memory free {free/2**30:.2f} GB of {total/2**30:.2f} GB")

from unsloth import FastLanguageModel  # noqa: E402

t = time.time()
model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-4B", max_seq_length=4096, load_in_4bit=True)
print(f"Qwen3-4B loaded in 4-bit in {time.time()-t:.0f} s; GPU memory used {torch.cuda.memory_allocated()/2**30:.2f} GB")

FastLanguageModel.for_inference(model)
msgs = [{"role": "user", "content": "Write a SQLite query that counts the rows of a table named users. Reply with SQL only."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to("cuda")
out = model.generate(input_ids=ids, max_new_tokens=40, do_sample=False)
print("Model answer:", tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip())
print("ALL CHECKS PASSED")
