"""Gemma 3, written with only the operations the compiler supports.

Differences from the usual code, none of which change the answers:
  - It always runs a full window of tokens. Short prompts are padded at the end,
    which the causal mask hides from the tokens before.
  - Token embeddings are looked up outside the model, on the CPU.
  - `select` picks the one position whose scores are needed, by a MatMul with a
    row that is 1 there and 0 elsewhere. Scoring all 128 would be 128 times the work.
  - The scores come in pieces, because the whole output layer is too large for
    one buffer on some phones.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .rope import rope


@dataclass
class GemmaConfig:
    """The defaults are Gemma 3 270M."""

    vocabulary: int = 262_144
    width: int = 640
    hidden: int = 2048
    layers: int = 18
    heads: int = 4
    head_width: int = 256
    eps: float = 1e-6
    local_base: float = 10_000.0
    global_base: float = 1_000_000.0
    global_every: int = 6  # Layers 6, 12 and 18 use the global RoPE base.
    window: int = 128  # Shorter than the sliding window, so all layers share a mask.
    score_pieces: int = 8


class Attention(nn.Module):
    """All heads share a single key and value head, through MatMul broadcasting."""

    def __init__(self, config, base):
        super().__init__()
        width, size = config.width, config.head_width
        self.heads, self.size, self.base = config.heads, size, base
        self.q_proj = nn.Linear(width, config.heads * size, bias=False)
        self.k_proj = nn.Linear(width, size, bias=False)
        self.v_proj = nn.Linear(width, size, bias=False)
        self.o_proj = nn.Linear(config.heads * size, width, bias=False)
        self.q_norm = nn.RMSNorm(size, eps=config.eps)
        self.k_norm = nn.RMSNorm(size, eps=config.eps)

    def split(self, x, heads):
        return x.reshape(1, -1, heads, self.size).transpose(1, 2)

    def forward(self, x, mask):
        query = rope(self.q_norm(self.split(self.q_proj(x), self.heads)), self.base)
        key = rope(self.k_norm(self.split(self.k_proj(x), 1)), self.base)
        value = self.split(self.v_proj(x), 1)
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.size**-0.5 + mask
        mixed = torch.matmul(torch.softmax(scores, dim=-1), value)
        return self.o_proj(mixed.transpose(1, 2).reshape(1, -1, self.heads * self.size))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.width, config.hidden, bias=False)
        self.up_proj = nn.Linear(config.width, config.hidden, bias=False)
        self.down_proj = nn.Linear(config.hidden, config.width, bias=False)

    def forward(self, x):
        gate = nn.functional.gelu(self.gate_proj(x), approximate="tanh")
        return self.down_proj(gate * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        is_global = (index + 1) % config.global_every == 0
        self.self_attn = Attention(config, config.global_base if is_global else config.local_base)
        self.mlp = FeedForward(config)
        for name in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            setattr(self, f"{name}_layernorm", nn.RMSNorm(config.width, eps=config.eps))

    def forward(self, x, mask):
        attended = self.self_attn(self.input_layernorm(x), mask)
        x = x + self.post_attention_layernorm(attended)
        return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


def causal_mask(window):
    """0 where a token may look, and a number that Softmax turns into 0 elsewhere."""
    return torch.full((window, window), -1e9).triu(1)


class Gemma(nn.Module):
    def __init__(self, config=GemmaConfig()):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(Layer(config, i) for i in range(config.layers))
        self.norm = nn.RMSNorm(config.width, eps=config.eps)
        # The same numbers turn tokens into embeddings and the result into scores.
        rows = config.vocabulary // config.score_pieces
        self.embedding = nn.ParameterList(
            nn.Parameter(torch.empty(rows, config.width)) for _ in range(config.score_pieces)
        )
        self.register_buffer("mask", causal_mask(config.window))

    def forward(self, embeddings, select):
        x = embeddings
        for layer in self.layers:
            x = layer(x, self.mask)
        last = self.norm(torch.matmul(select, x))
        return tuple(nn.functional.linear(last, piece) for piece in self.embedding)

    def inputs(self, tokens):
        """Returns (embeddings, select) for a list of up to `window` token ids."""
        window, rows = self.config.window, len(self.embedding[0])
        if not 0 < len(tokens) <= window:
            raise ValueError(f"need 1 to {window} tokens, got {len(tokens)}")
        padded = list(tokens) + [0] * (window - len(tokens))
        embeddings = torch.stack([self.embedding[t // rows][t % rows] for t in padded])
        select = torch.zeros(1, 1, window)
        select[0, 0, len(tokens) - 1] = 1.0
        return (embeddings * self.config.width**0.5)[None].detach(), select

    def load_hugging_face(self, weights):
        """Copies weights from a Hugging Face state dict, checking that all are used."""
        weights = {name.removeprefix("model."): value for name, value in weights.items()}
        weights.pop("lm_head.weight", None)  # Tied to the embedding.
        embedding = weights.pop("embed_tokens.weight")
        loaded = {
            # Hugging Face stores norm scales as the difference from 1.
            name: 1.0 + value.float() if "norm" in name else value.float()
            for name, value in weights.items()
        }
        for i, piece in enumerate(embedding.float().chunk(self.config.score_pieces)):
            loaded[f"embedding.{i}"] = piece
        loaded["mask"] = self.mask
        self.load_state_dict(loaded, assign=True)
        return self
