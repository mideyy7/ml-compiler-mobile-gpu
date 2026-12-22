"""Runs small random graphs with every combination of compiler passes.

Each graph must match PyTorch whichever passes are on. The seeds are fixed, so
a failure can be repeated.
"""

import json
import random

import pytest

torch = pytest.importorskip("torch")
from pipeline import export_all, run_all  # noqa: E402
from torch import nn  # noqa: E402

GRAPHS = 30
PASSES = {
    "none": (),
    "fusion": ("--fusion",),
    "memory": ("--memory",),
    "both": ("--fusion", "--memory"),
}


class RandomGraph(nn.Module):
    """A random chain of operations with branches, reuse and several outputs.

    All values are [size, size], [1, size] or [size, 1], so any two of them
    broadcast and any two square ones can be multiplied as matrices.
    """

    def __init__(self, seed):
        super().__init__()
        rng = random.Random(seed)
        self.size = rng.randint(2, 24)
        shapes = [(self.size, self.size), (1, self.size), (self.size, 1)]
        self.inputs = [shapes[0]] + rng.choices(shapes, k=rng.randint(0, 2))
        self.weight = nn.Parameter(torch.randn(self.size, self.size))
        self.scale = nn.Parameter(torch.randn(self.size))
        square = [i for i, shape in enumerate(self.inputs) if shape == shapes[0]]
        count = len(self.inputs)
        self.steps = []
        for _ in range(rng.randint(4, 14)):
            kind = rng.choice(["matmul", "matmul_weight", "add", "add", "mul", "mul", "gelu",
                               "gelu", "softmax", "rms_norm", "reshape", "transpose"])
            # Mostly continue from recent values, which makes long fusable chains.
            a = rng.choice(square[-2:]) if rng.random() < 0.8 else rng.choice(square)
            b = rng.choice(square) if kind == "matmul" else rng.randrange(count)
            self.steps.append((kind, a, b))
            square.append(count)
            count += 1
        # The last value, plus sometimes one from the middle that others also use.
        self.outputs = [count - 1]
        middle = rng.randrange(len(self.inputs), count)
        if rng.random() < 0.5 and middle != count - 1:
            self.outputs.insert(0, middle)

    def forward(self, *inputs):
        values = list(inputs)
        for kind, a, b in self.steps:
            x, y = values[a], values[b]
            # Dividing by the size keeps values near 1 through a chain of MatMuls.
            values.append({
                "matmul": lambda: torch.matmul(x, y) * (1 / self.size),
                "matmul_weight": lambda: torch.matmul(x, self.weight) * (1 / self.size),
                "add": lambda: x + y,
                "mul": lambda: x * y,
                "gelu": lambda: nn.functional.gelu(x, approximate="tanh"),
                "softmax": lambda: torch.softmax(x, -1),
                "rms_norm": lambda: nn.functional.rms_norm(x, (self.size,), self.scale, 1e-6),
                "reshape": lambda: x.reshape(1, -1).reshape(self.size, self.size),
                "transpose": lambda: x.transpose(0, 1),
            }[kind]())
        return tuple(values[i] for i in self.outputs)


def random_graph(seed):
    torch.manual_seed(seed)
    model = RandomGraph(seed)
    return model, tuple(torch.randn(shape) for shape in model.inputs)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """All graphs, exported once and used with every combination of passes."""
    directory = tmp_path_factory.mktemp("graphs")
    cases = {f"graph-{seed}": random_graph(seed) for seed in range(GRAPHS)}
    export_all(cases, directory)
    return directory, list(cases)


@pytest.mark.parametrize("passes", PASSES)
def test_random_graphs(exported, passes):
    directory, names = exported
    run_all(names, directory, passes, PASSES[passes])

    # Make sure the passes had something to do, or the test proves nothing.
    fewer_dispatches = reused_memory = 0
    for name in names:
        model = json.loads((directory / name / "model/model.json").read_text())
        bundle = json.loads((directory / name / passes / "bundle.json").read_text())
        fewer_dispatches += len(bundle["dispatches"]) < len(model["ops"])
        reused_memory += bundle["tensors_bytes"] < bundle["tensors_bytes_without_reuse"]
        assert bundle["tensors_bytes"] >= bundle["tensors_bytes_lower_bound"]
    assert (fewer_dispatches > GRAPHS / 2) == ("--fusion" in PASSES[passes])
    assert (reused_memory > GRAPHS / 2) == ("--memory" in PASSES[passes])
