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
