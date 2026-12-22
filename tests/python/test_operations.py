"""Runs each operation on the GPU with random shapes and values.

The seeds are fixed, so a failure can be repeated.
"""

import random

import pytest

torch = pytest.importorskip("torch")
from pipeline import export_all, run_all  # noqa: E402
from mlc_export.rope import rope  # noqa: E402
from torch import nn  # noqa: E402

CASES = 12


class Apply(nn.Module):
    """Wraps a function so that it can be exported as a model."""

    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *inputs):
        return self.function(*inputs)


def random_shape(rng, max_rank=4, max_size=40):
    return [rng.randint(1, max_size if i > 1 else 5) for i in range(4)][-rng.randint(1, max_rank):]


def values(rng, shape):
    """Normal values, at a scale that varies from case to case."""
    return torch.randn(shape) * rng.choice([0.1, 1.0, 5.0])


def broadcastable(rng, shape):
    """Drops leading dimensions and turns some of the others into 1."""
    kept = shape[rng.randint(0, len(shape) - 1):]
    return [1 if rng.random() < 0.3 else size for size in kept]


def binary(rng, function):
    shape = random_shape(rng)
    a, b = values(rng, shape), values(rng, broadcastable(rng, shape))
    return function, ((a, b) if rng.random() < 0.5 else (b, a))


def matmul(rng):
    rows, inner, columns = (rng.randint(1, 80) for _ in range(3))
    batch = random_shape(rng, max_rank=2, max_size=5) if rng.random() < 0.7 else []
    batches = [batch, broadcastable(rng, batch) if batch else []]
    rng.shuffle(batches)
    a = values(rng, batches[0] + [rows, inner])
    b = values(rng, batches[1] + [inner, columns])
    return torch.matmul, (a, b)


class HalfWeight(nn.Module):
    """Multiplies by a matrix that the exporter can store as bf16."""

    def __init__(self, rng):
        super().__init__()
        self.inner, columns = rng.randint(1, 60), rng.randint(1, 60)
        weight = values(rng, [self.inner, columns])
        self.weight = nn.Parameter(weight.to(torch.bfloat16).float())

    def forward(self, x):
        return torch.matmul(x, self.weight)


def matmul_bf16(rng):
    model = HalfWeight(rng)
    return model, (values(rng, [rng.randint(1, 30), model.inner]),)


def gelu(rng):
    x = values(rng, random_shape(rng))
    # Large values overflow a careless tanh.
    x.view(-1)[0] = rng.choice([-100.0, 100.0])
    return lambda x: nn.functional.gelu(x, approximate="tanh"), (x,)


def softmax(rng):
    x = values(rng, random_shape(rng))
    # Large values overflow a careless exp. Attention masks are very negative.
    x.view(-1)[0] = rng.choice([200.0, -1e9])
    return lambda x: torch.softmax(x, -1), (x,)


def rms_norm(rng):
    x = values(rng, random_shape(rng))
    if x.dim() > 1:
        x[0] = 0.0  # Only eps keeps an all-zero row from dividing by zero.
    eps = rng.choice([None, 1e-6, 1e-2])
    return (
        lambda x, scale: nn.functional.rms_norm(x, scale.shape, scale, eps),
        (x, values(rng, x.shape[-1:])),
    )


def reshape(rng):
    shape = random_shape(rng)
    flat = [size for size in shape for size in ([2, size // 2] if size % 2 == 0 else [size])]
    target = rng.choice([[-1], [1, *shape], flat, [shape[0], -1]])
    return lambda x: x.reshape(target), (values(rng, shape),)


def transpose(rng):
    shape = random_shape(rng)
    order = rng.sample(range(len(shape)), len(shape))
    return lambda x: x.permute(order), (values(rng, shape),)


def rotate(rng):
    shape = random_shape(rng, max_rank=2) + [rng.randint(1, 128), 2 * rng.randint(1, 64)]
    base = rng.choice([10_000.0, 1_000_000.0])
    return lambda x: rope(x, base), (values(rng, shape),)


OPERATIONS = {
    "Add": lambda rng: binary(rng, torch.add),
    "Mul": lambda rng: binary(rng, torch.mul),
    "MatMul": matmul,
    "MatMul_bf16": matmul_bf16,
    "GELU": gelu,
    "Softmax": softmax,
    "RMSNorm": rms_norm,
    "Reshape": reshape,
    "Transpose": transpose,
    "RoPE": rotate,
}


def random_case(name, number):
    rng = random.Random(f"{name}-{number}")
    torch.manual_seed(rng.randrange(2**31))
    function, inputs = OPERATIONS[name](rng)
    return function if isinstance(function, nn.Module) else Apply(function), inputs


@pytest.mark.parametrize("name", OPERATIONS)
def test_operation(tmp_path, name):
    cases = {f"{name}-{i}": random_case(name, i) for i in range(CASES)}
    export_all(cases, tmp_path)
    run_all(cases, tmp_path)


TILINGS = ["1x4@16x4", "2x4@8x8", "3x12@5x3", "4x4@8x8", "4x8@8x4", "8x16@2x16"]


def tiled_case(number):
    """A MatMul whose sizes are often, but not always, multiples of 4 or of a tile."""
    rng = random.Random(f"tiled-{number}")
    torch.manual_seed(rng.randrange(2**31))
    rows, inner, columns = (
        rng.randint(1, 20) * rng.choice([1, 4, 4]) for _ in range(3)
    )
    if number % 2:
        model = HalfWeight(rng)
        model.inner = inner
        weight = values(rng, [inner, columns]).to(torch.bfloat16).float()
        model.weight = nn.Parameter(weight)
        return model, (values(rng, [rng.randint(1, 3), rows, inner]),)
    a, b = values(rng, [2, 1, rows, inner]), values(rng, [3, inner, columns])
    bias = values(rng, [columns])
    # With fusion on, the last steps run inside the MatMul's shader.
    return Apply(
        lambda a, b, bias: nn.functional.gelu(torch.matmul(a, b) + bias, approximate="tanh")
    ), (a, b, bias)


@pytest.mark.parametrize("tiling", TILINGS)
def test_tiled_matmul(tmp_path, tiling):
    cases = {f"tiled-{i}": tiled_case(i) for i in range(2 * CASES)}
    export_all(cases, tmp_path)
    run_all(cases, tmp_path, options=("--fusion", "--matmul", tiling))
