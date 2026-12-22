"""Checks the exporter by interpreting the exported graph and comparing with PyTorch.

Run with: python3 -m pytest tests/python
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from mlc_export.export import UnsupportedOperation, export_model  # noqa: E402
from mlc_export.models import DigitMLP  # noqa: E402


def run(directory, x):
    """Interprets model.json directly, with no knowledge of the original model."""
    document = json.loads((directory / "model.json").read_text())
    raw = (directory / "weights.bin").read_bytes()
    values = {}
    for i, tensor in enumerate(document["tensors"]):
        if tensor["kind"] == "input":
            values[i] = x
        elif tensor["kind"] == "weight":
            count = int(np.prod(tensor["shape"]))
            data = np.frombuffer(raw, "<f4", count, tensor["offset"]).copy()
            values[i] = torch.from_numpy(data).reshape(tensor["shape"])
    for op in document["ops"]:
        a = [values[i] for i in op["inputs"]]
        k = op["attributes"]
        result = {
            "MatMul": lambda: a[0] @ a[1],
            "Add": lambda: a[0] + a[1],
            "Mul": lambda: a[0] * a[1],
            "GELU": lambda: nn.functional.gelu(a[0], approximate=k["approximate"]),
            "Softmax": lambda: torch.softmax(a[0], k["axis"]),
            "RMSNorm": lambda: a[0] / (a[0].pow(2).mean(-1, True) + k["eps"]).sqrt() * a[1],
            "Reshape": lambda: a[0].reshape(k["shape"]),
            "Transpose": lambda: a[0].permute(k["perm"]),
        }[op["type"]]()
        assert list(result.shape) == document["tensors"][op["output"]]["shape"]
        values[op["output"]] = result
    outputs = [i for i, t in enumerate(document["tensors"]) if t["kind"] == "output"]
    return values[outputs[0]]


class EveryOperation(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 4)
        self.no_bias = nn.Linear(4, 4, bias=False)
        self.norm = nn.RMSNorm(4, eps=1e-6)
        self.default_eps = nn.RMSNorm(4)

    def forward(self, x):
        x = self.default_eps(self.no_bias(self.norm(nn.functional.gelu(self.linear(x)))))
        x = x.reshape(1, 3, 2, -1).permute(0, 2, 1, 3).transpose(-1, -2)
        x = torch.matmul(x, x.transpose(2, 3)) * 0.5 + 1
        return torch.softmax(x, dim=3)


@pytest.mark.parametrize("model, shape", [(DigitMLP(), (1, 784)), (EveryOperation(), (3, 8))])
def test_exported_graph_matches_pytorch(tmp_path, model, shape):
    x = torch.randn(shape)
    export_model(model, x, tmp_path, "test")
    with torch.no_grad():
        expected = model(x)
    torch.testing.assert_close(run(tmp_path, x), expected, rtol=1e-5, atol=1e-6)


def test_saves_reference_samples(tmp_path):
    model = DigitMLP()
    samples = [torch.randn(1, 784) for _ in range(3)]
    export_model(model, samples[0], tmp_path, "test", samples)
    inputs = np.fromfile(tmp_path / "inputs.bin", "<f4").reshape(3, 1, 784)
    expected = np.fromfile(tmp_path / "expected.bin", "<f4").reshape(3, 1, 10)
    np.testing.assert_array_equal(inputs[2], samples[2].numpy())
    np.testing.assert_allclose(expected.sum(-1), 1, atol=1e-6)


def test_shared_weights_are_stored_once(tmp_path):
    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(4))

        def forward(self, x):
            return (x * self.w + self.w) * 2.0 * 2.0

    document = export_model(Shared(), torch.randn(1, 4), tmp_path, "test")
    assert [t["name"] for t in document["tensors"] if t["kind"] == "weight"] == ["w", "constant_2.0"]


def test_unsupported_operations_are_named(tmp_path):
    with pytest.raises(UnsupportedOperation, match="relu"):
        export_model(nn.Sequential(nn.Linear(4, 4), nn.ReLU()), torch.randn(1, 4), tmp_path, "test")


def test_saves_several_inputs_in_order(tmp_path):
    class Sum(nn.Module):
        def forward(self, a, b):
            return a + b

    a, b = torch.randn(2, 3), torch.randn(3)
    document = export_model(Sum(), (a, b), tmp_path, "test")
    assert [t["kind"] for t in document["tensors"]] == ["input", "input", "output"]
    saved = np.fromfile(tmp_path / "inputs.bin", "<f4")
    np.testing.assert_array_equal(saved, np.concatenate([a.numpy().ravel(), b.numpy().ravel()]))


def test_outputs_must_be_in_order(tmp_path):
    class Two(nn.Module):
        def __init__(self, swap):
            super().__init__()
            self.swap = swap

        def forward(self, x):
            first = x + 1.0
            second = first * 2.0
            return (second, first) if self.swap else (first, second)

    x = torch.tensor([1.0, 2.0])
    export_model(Two(False), x, tmp_path, "test")
    assert np.fromfile(tmp_path / "expected.bin", "<f4").tolist() == [2, 3, 4, 6]
    with pytest.raises(UnsupportedOperation, match="in the order computed"):
        export_model(Two(True), x, tmp_path, "test")


def test_stores_bf16_only_when_nothing_is_lost(tmp_path):
    exact = nn.Linear(3, 3, bias=False)
    exact.weight.data = exact.weight.data.to(torch.bfloat16).float()
    document = export_model(exact, torch.randn(1, 3), tmp_path, "test")
    weight = next(t for t in document["tensors"] if t["kind"] == "weight")
    assert weight["dtype"] == "bf16"
    # 9 values of 2 bytes, padded to a whole number of 4-byte words.
    data = (tmp_path / "weights.bin").read_bytes()
    assert len(data) == 20
    half = torch.from_numpy(np.frombuffer(data[:18], "<i2").copy()).view(torch.bfloat16)
    assert torch.equal(half.float().reshape(3, 3), exact.weight.T)

    exact.weight.data[0, 0] = 1 + 2**-20
    document = export_model(exact, torch.randn(1, 3), tmp_path, "test")
    assert next(t for t in document["tensors"] if t["kind"] == "weight")["dtype"] == "f32"


def test_plain_tensor_attributes_are_weights(tmp_path):
    class Offset(nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.tensor([1.0, 2.0])  # Neither a parameter nor a buffer.

        def forward(self, x):
            return x + self.offset

    document = export_model(Offset(), torch.zeros(2), tmp_path, "test")
    assert [t["kind"] for t in document["tensors"]] == ["input", "weight", "output"]
