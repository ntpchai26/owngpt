import unittest

import torch

from model import CharacterTokenizer, GPTConfig, GPTLanguageModel


class CharacterTokenizerTests(unittest.TestCase):
    def test_round_trip_and_unknown_characters(self):
        tokenizer = CharacterTokenizer("hello")
        self.assertEqual(tokenizer.decode(tokenizer.encode("hello")), "hello")
        self.assertEqual(tokenizer.encode("?"), [tokenizer.unknown_id])

    def test_serialized_vocabulary_can_be_restored(self):
        tokenizer = CharacterTokenizer("vamica")
        restored = CharacterTokenizer.from_dict(tokenizer.to_dict())
        self.assertEqual(restored.encode("vamia"), tokenizer.encode("vamia"))


class GPTLanguageModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = GPTConfig(
            vocab_size=12,
            block_size=8,
            n_layer=1,
            n_head=2,
            n_embd=8,
            dropout=0,
        )
        self.model = GPTLanguageModel(self.config)

    def test_forward_returns_logits_and_loss(self):
        inputs = torch.randint(0, self.config.vocab_size, (2, 6))
        targets = torch.randint(0, self.config.vocab_size, (2, 6))
        logits, loss = self.model(inputs, targets)
        self.assertEqual(tuple(logits.shape), (2, 6, self.config.vocab_size))
        self.assertTrue(torch.isfinite(loss))

    def test_generation_appends_requested_number_of_tokens(self):
        prompt = torch.tensor([[1, 2, 3]])
        generated = self.model.generate(prompt, max_new_tokens=4)
        self.assertEqual(generated.shape, (1, 7))

    def test_future_tokens_do_not_change_earlier_logits(self):
        self.model.eval()
        first = torch.tensor([[1, 2, 3, 4]])
        changed_future = torch.tensor([[1, 2, 9, 8]])
        first_logits, _ = self.model(first)
        changed_logits, _ = self.model(changed_future)
        torch.testing.assert_close(first_logits[:, :2], changed_logits[:, :2])

    def test_rejects_sequences_longer_than_context(self):
        with self.assertRaises(ValueError):
            self.model(torch.ones((1, 9), dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
