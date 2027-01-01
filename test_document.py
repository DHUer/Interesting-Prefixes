"""Check the causal prefix and suffix controls with a tiny local random model."""
import unittest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import batch
from capacity import groups
from document import execute, PLANS


class DocumentTest(unittest.TestCase):
    @torch.inference_mode()
    def test_logits(self):
        config = Qwen2Config(vocab_size=32, hidden_size=32, num_hidden_layers=2,
                             intermediate_size=64, num_attention_heads=4, num_key_value_heads=2)
        torch.manual_seed(7)
        model = Qwen2ForCausalLM(config).eval()
        doc = [1, 4, 7, 9, 8, 12, 22, 1]
        tails = [[12, 2, 3], [5, 7, 7, 6, 1]]
        logits = [model(torch.tensor([doc+q])).logits[0, -1] for q in tails]
        for yes, no in [(2, 3), (3, 2)]:
            expected = [float(v[yes]-v[no]) for v in logits]
            for plan in PLANS:
                n = 1 if plan in ("stop", "retain") and expected[0] >= 0 else 2
                result = execute(model, doc, tails, yes, no, plan)
                self.assertEqual(len(result["margins"]), n)
                torch.testing.assert_close(torch.tensor(result["margins"]), torch.tensor(expected[:n]),
                                           atol=1e-5, rtol=1e-5)

    def test_matched_groups(self):
        budget = batch.BUDGET
        try:
            for width in ("32", "128"):
                lengths = [66 - (j % 18) for j in range(128)]
                self.assertEqual(groups(lengths, "reuse"+width), groups(lengths, "fresh"+width))
        finally:
            batch.BUDGET = budget


if __name__ == "__main__":
    unittest.main()
