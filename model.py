"""A small character-level decoder-only Transformer initialized from scratch."""

from dataclasses import asdict, dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.1

    def __post_init__(self):
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")
        if self.block_size < 1:
            raise ValueError("block_size must be positive.")
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive.")
        if self.n_head < 1 or self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by a positive n_head.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in the range [0, 1).")

    def to_dict(self):
        return asdict(self)


class CharacterTokenizer:
    """Maps characters to integer IDs; ID zero is reserved for unknown text."""

    def __init__(self, characters):
        self.characters = sorted(set(characters))
        if not self.characters:
            raise ValueError("Tokenizer needs at least one training character.")
        self.unknown_id = 0
        self.stoi = {character: index + 1 for index, character in enumerate(self.characters)}
        self.itos = {index + 1: character for index, character in enumerate(self.characters)}

    @property
    def vocab_size(self):
        return len(self.characters) + 1

    def encode(self, text):
        return [self.stoi.get(character, self.unknown_id) for character in text]

    def decode(self, token_ids):
        return "".join(self.itos.get(int(token_id), "") for token_id in token_ids)

    def to_dict(self):
        return {"characters": self.characters}

    @classmethod
    def from_dict(cls, data):
        return cls(data["characters"])


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.projection = nn.Linear(config.n_embd, config.n_embd)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, inputs):
        batch_size, sequence_length, channels = inputs.shape
        qkv = self.qkv(inputs).view(
            batch_size, sequence_length, 3, self.n_head, self.head_size
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        weights = query @ key.transpose(-2, -1) / sqrt(self.head_size)
        weights = weights.masked_fill(
            ~self.causal_mask[:sequence_length, :sequence_length],
            torch.finfo(weights.dtype).min,
        )
        weights = self.attention_dropout(F.softmax(weights, dim=-1))
        attended = weights @ value
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, channels
        )
        return self.residual_dropout(self.projection(attended))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, inputs):
        return self.layers(inputs)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.n_embd)
        self.feed_forward = FeedForward(config)

    def forward(self, inputs):
        hidden = inputs + self.attention(self.attention_norm(inputs))
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))


class GPTLanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(
            *(TransformerBlock(config) for _ in range(config.n_layer))
        )
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.language_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.language_head.weight = self.token_embedding.weight
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, token_ids, targets=None):
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch, sequence).")
        _, sequence_length = token_ids.shape
        if sequence_length > self.config.block_size:
            raise ValueError(
                f"Input length {sequence_length} exceeds block size {self.config.block_size}."
            )

        positions = torch.arange(sequence_length, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)
        logits = self.language_head(self.final_norm(self.blocks(hidden)))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    @torch.inference_mode()
    def generate(self, token_ids, max_new_tokens, temperature=0.8, top_k=20):
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero.")
        if token_ids.ndim != 2 or token_ids.size(1) == 0:
            raise ValueError("Generation needs a non-empty (batch, sequence) tensor.")

        self.eval()
        generated = token_ids
        for _ in range(max_new_tokens):
            context = generated[:, -self.config.block_size :]
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                count = min(top_k, logits.size(-1))
                threshold = torch.topk(logits, count).values[:, -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            generated = torch.cat((generated, next_token), dim=1)
        return generated
