"""Rotary position embedding as a single operation that torch.export keeps whole."""

import torch


def rope_table(positions, size, base):
    """Returns [positions, size]: for each position the cosines, then the sines.

    Uses the same 32-bit steps as Hugging Face, so the results are identical.
    """
    frequency = 1.0 / (base ** (torch.arange(0, size, 2, dtype=torch.float32) / size))
    angle = torch.arange(positions, dtype=torch.float32)[:, None] * frequency
    return torch.cat((angle.cos(), angle.sin()), dim=-1)


@torch.library.custom_op("mlc::rope", mutates_args=())
def rope(x: torch.Tensor, base: float) -> torch.Tensor:
    """Rotates `x`, shaped [..., positions, size], by its position."""
    cosine, sine = rope_table(x.shape[-2], x.shape[-1], base).chunk(2, dim=-1)
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cosine - second * sine, second * cosine + first * sine), dim=-1)


@rope.register_fake
def _(x, base):
    return torch.empty_like(x)
