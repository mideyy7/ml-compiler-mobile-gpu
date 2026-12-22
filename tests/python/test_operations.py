"""Runs each operation on the GPU with random shapes and values.

The seeds are fixed, so a failure can be repeated.
"""

import random

import pytest

torch = pytest.importorskip("torch")
from pipeline import export_all, run_all  # noqa: E402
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


OPERATIONS = {
    "Add": lambda rng: binary(rng, torch.add),
    "Mul": lambda rng: binary(rng, torch.mul),
    "MatMul": matmul,
    "GELU": gelu,
    "Softmax": softmax,
}


def random_case(name, number):
    rng = random.Random(f"{name}-{number}")
    torch.manual_seed(rng.randrange(2**31))
    function, inputs = OPERATIONS[name](rng)
    return Apply(function), inputs


@pytest.mark.parametrize("name", OPERATIONS)
def test_operation(tmp_path, name):
    cases = {f"{name}-{i}": random_case(name, i) for i in range(CASES)}
    export_all(cases, tmp_path)
    run_all(cases, tmp_path)
