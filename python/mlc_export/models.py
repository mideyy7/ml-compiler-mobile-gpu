"""The digit models, written with only the operations the compiler supports."""

import torch
from torch import nn


class DigitMLP(nn.Module):
    """Three linear layers over a flattened 28 x 28 image. Returns probabilities."""

    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(784, 128)
        self.hidden2 = nn.Linear(128, 64)
        self.classify = nn.Linear(64, 10)
        self.gelu = nn.GELU(approximate="tanh")

    def logits(self, x):
        x = self.gelu(self.hidden1(x))
        x = self.gelu(self.hidden2(x))
        return self.classify(x)

    def forward(self, x):
        return torch.softmax(self.logits(x), dim=-1)


class Block(nn.Module):
    """One transformer layer: attention, then a feed-forward part."""

    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.RMSNorm(width, eps=1e-6)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.feed_forward_norm = nn.RMSNorm(width, eps=1e-6)
        self.expand = nn.Linear(width, hidden)
        self.contract = nn.Linear(hidden, width)
        self.gelu = nn.GELU(approximate="tanh")

    def split_heads(self, x):
        # [batch, tokens, width] -> [batch, heads, tokens, width of one head]
        _, tokens, width = x.shape
        return x.reshape(-1, tokens, self.heads, width // self.heads).transpose(1, 2)

    def attention(self, x):
        _, tokens, width = x.shape
        query, key, value = (self.split_heads(f(x)) for f in (self.query, self.key, self.value))
        scores = torch.matmul(query, key.transpose(-2, -1)) * (width // self.heads) ** -0.5
        mixed = torch.matmul(torch.softmax(scores, dim=-1), value)
        return self.project(mixed.transpose(1, 2).reshape(-1, tokens, width))

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.contract(self.gelu(self.expand(self.feed_forward_norm(x))))


class DigitViT(nn.Module):
    """A tiny vision transformer. Takes [1, 28, 28] and returns probabilities.

    The image becomes 16 patches of 7 x 7 pixels. There is no class token,
    because that needs an operation to join tensors: the classifier reads all
    patches instead.
    """

    def __init__(self, width=64, heads=4, hidden=128, layers=2):
        super().__init__()
        self.embed = nn.Linear(49, width)
        self.position = nn.Parameter(torch.randn(16, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, heads, hidden) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.classify = nn.Linear(16 * width, 10)

    def logits(self, x):
        patches = x.reshape(-1, 4, 7, 4, 7).transpose(2, 3).reshape(-1, 16, 49)
        x = self.embed(patches) + self.position
        for block in self.blocks:
            x = block(x)
        return self.classify(self.norm(x).reshape(-1, 16 * x.shape[-1]))

    def forward(self, x):
        return torch.softmax(self.logits(x), dim=-1)
