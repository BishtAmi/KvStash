"""Single-sequence CPU Qwen2 prefill with shared KVStash prefix blocks."""
import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

BRIDGE = Path(__file__).resolve().parents[2] / "target/debug/kv-bridge"
if sys.platform == "win32":
    BRIDGE = BRIDGE.with_suffix(".exe")


class SharedPrefill:
    def __init__(self, model, block=16, address="127.0.0.1:7070"):
        cfg = model.config
        if (cfg.model_type != "qwen2" or getattr(cfg, "use_sliding_window", False)
                or model.dtype != torch.float32 or model.device.type != "cpu"
                or sys.byteorder != "little" or block < 1):
            raise ValueError("Requires full-attention CPU FP32 Qwen2 and positive block size")
        self.model = model.eval()
        self.address = address
        self.block = block
        # One block: [layer, key/value, batch, KV head, token, head dimension].
        self.shape = (cfg.num_hidden_layers, 2, 1, cfg.num_key_value_heads,
                      block, cfg.hidden_size // cfg.num_attention_heads)
        self.size = torch.Size(self.shape).numel() * 4
        # PUT_CHILD includes two keys, a 13-byte header/length and a 32-byte digest.
        if self.size > 16 * 1024 * 1024 - 77:
            raise ValueError("KV block exceeds frame limit, reduce block size")
        # Hash once per loaded model. Token IDs are chained separately in Rust.
        identity = ["qwen2-f32le-v1", self.shape, cfg.to_dict(),
                    transformers.__version__, torch.__version__, cfg._attn_implementation]
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
        for name, weight in model.state_dict().items():
            digest.update(name.encode())
            digest.update(weight.contiguous().numpy().data)
        self.fingerprint = digest.digest()

    def transfer(self, operation, ids, skip=0, payload=b""):
        header = self.fingerprint + struct.pack("<4I", self.block, self.size, len(ids), skip)
        tokens = struct.pack(f"<{len(ids)}I", *ids)
        return subprocess.run(
            [BRIDGE, operation, self.address], input=header + tokens + payload,
            stdout=subprocess.PIPE, check=True, timeout=30,
        ).stdout

    @torch.inference_mode()
    def prefill(self, input_ids):
        """Return next-token logits, live generation cache and reused token count."""
        if (input_ids.ndim != 2 or input_ids.shape[0] != 1
                or not 0 < input_ids.shape[1] <= self.model.config.max_position_embeddings):
            raise ValueError("Expected one nonempty prompt within the context window")
        ids = input_ids[0].tolist()
        # KV alone does not contain the final logits. Always evaluate the last
        # token, even when the entire prompt ends exactly on a block boundary.
        prefix = ids[:-1]
        raw = b""
        available = True
        if len(prefix) >= self.block:
            try:
                raw = self.transfer("get", prefix)
            except (OSError, subprocess.SubprocessError) as error:
                print(f"Cache unavailable, computing locally: {error}", file=sys.stderr)
                available = False
        hits = len(raw) // self.size
        reused = hits * self.block
        cache = DynamicCache(config=self.model.config)
        if hits:
            blocks = torch.frombuffer(bytearray(raw), dtype=torch.float32).view(hits, *self.shape)
            for layer in range(self.shape[0]):
                keys, values = blocks[:, layer].unbind(1)
                cache.update(torch.cat(keys.unbind(), dim=2),
                             torch.cat(values.unbind(), dim=2), layer)

        result = self.model(input_ids=input_ids[:, reused:], past_key_values=cache,
                            use_cache=True, logits_to_keep=1)
        if available and hits < len(ids) // self.block:
            chunks = []
            for start in range(reused, len(ids) - self.block + 1, self.block):
                span = slice(start, start + self.block)
                chunk = torch.stack([
                    torch.stack((layer.keys[:, :, span], layer.values[:, :, span]))
                    for layer in cache.layers
                ])
                if tuple(chunk.shape) != self.shape or chunk.dtype != torch.float32:
                    raise ValueError("Unexpected KV layout")
                chunks.append(chunk.numpy().tobytes())
            try:
                self.transfer("put", ids, hits, b"".join(chunks))
            except (OSError, subprocess.SubprocessError) as error:
                print(f"Cache write failed: {error}", file=sys.stderr)
        return result.logits[:, -1], cache, reused


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", default="Answer the following geography question in one word. "
                        "Use the English name of the city. The capital of France is")
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--address", default="127.0.0.1:7070")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                                                attn_implementation="eager")
    engine = SharedPrefill(model, args.block, args.address)
    tokens = tokenizer(args.prompt, return_tensors="pt").input_ids
    logits, cache, reused = engine.prefill(tokens)
    print(f"Prompt tokens: {tokens.numel()}, reused: {reused}, KV block bytes: {engine.size}")
    if args.verify:
        expected = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1]
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(logits.argmax(-1), expected.argmax(-1))
        print("Full-prefill logits and greedy next token verified")
    print("Next token:", repr(tokenizer.decode(logits.argmax(-1).tolist())))


if __name__ == "__main__":
    main()
