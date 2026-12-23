"""Benchmark CPU prefill against a freshly started local kv-server."""
import statistics
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvstash import SharedPrefill


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    engine = SharedPrefill(model)
    print(name, torch.__version__, transformers.__version__, engine.size, flush=True)
    context = tokenizer.encode("Read the following report and summarize the main findings. " * 64)
    for prefix in (16, 128, 512):
        timings = {"direct": [], "cold": [], "warm": []}
        for trial in range(11):
            # Unique first token prevents hits across trials and lengths.
            ids = torch.tensor([[prefix + trial] + context[:prefix + 7]])
            assert ids.numel() == prefix + 8
            order = ("direct", "cold", "warm") if trial % 2 else ("cold", "warm", "direct")
            outputs = {}
            for mode in order:
                start = time.perf_counter()
                if mode == "direct":
                    result = model(ids, use_cache=True, logits_to_keep=1)
                    logits, cache, reused = result.logits[:, -1], result.past_key_values, 0
                    del result
                else:
                    logits, cache, reused = engine.prefill(ids)
                elapsed = (time.perf_counter() - start) * 1000
                if reused != (prefix if mode == "warm" else 0):
                    raise RuntimeError(f"{mode}: reused {reused} tokens. Check bridge and restart server.")
                outputs[mode] = logits
                del cache
                if trial:
                    timings[mode].append(elapsed)
            for mode in ("cold", "warm"):
                torch.testing.assert_close(outputs[mode], outputs["direct"], atol=1e-3, rtol=1e-4)
                torch.testing.assert_close(outputs[mode].argmax(-1), outputs["direct"].argmax(-1))
        print(f"{prefix} reused / {ids.numel()} tokens")
        for mode, samples in timings.items():
            print(f"{mode}: median {statistics.median(samples):.3f} ms, "
                  f"mean {statistics.mean(samples):.3f} ms", flush=True)


if __name__ == "__main__":
    main()
