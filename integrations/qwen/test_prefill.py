"""Run against a local kv-server. No pretrained checkpoint required."""
import copy
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from kvstash import SharedPrefill


class PrefillTest(unittest.TestCase):
    def setUp(self):
        config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=64)
        self.model = Qwen2ForCausalLM(config).eval()
        self.engine = SharedPrefill(self.model, block=4)

    @torch.inference_mode()
    def check_prompt(self, engine, ids, expected_hits):
        tokens = torch.tensor([ids])
        logits, cache, reused = engine.prefill(tokens)
        self.assertEqual(reused, expected_hits)
        self.assertEqual(cache.get_seq_length(), len(ids))
        baseline = engine.model(tokens, use_cache=False).logits[:, -1]
        torch.testing.assert_close(logits, baseline)
        # A restored cache must also support the following decode step.
        next_id = logits.argmax(-1, keepdim=True)
        decoded = engine.model(next_id, past_key_values=cache).logits[:, -1]
        full = engine.model(torch.cat((tokens, next_id), dim=1), use_cache=False)
        torch.testing.assert_close(decoded, full.logits[:, -1])

    def test_shared_prefix_and_boundaries(self):
        ids = list(range(12))
        self.check_prompt(self.engine, ids, 0)
        reader = SharedPrefill(copy.deepcopy(self.model), block=4)
        self.check_prompt(reader, ids + [22], 12)
        self.check_prompt(reader, ids, 8)
        self.check_prompt(reader, ids[:6] + [31, 32, 33], 4)
        self.check_prompt(reader, ids[:3], 0)
        with torch.no_grad():
            self.model.model.embed_tokens.weight[0, 0] += 1
        self.check_prompt(SharedPrefill(self.model, block=4), ids, 0)

    def test_unavailable_cache(self):
        with patch.object(self.engine, "transfer", side_effect=ConnectionError("offline")):
            self.check_prompt(self.engine, list(range(9)), 0)


if __name__ == "__main__":
    unittest.main()
