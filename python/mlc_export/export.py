"""Turns a PyTorch model into the compiler's model.json and weights.bin.

Only the operations the compiler supports are accepted. Anything else stops
with an error that names the operation, instead of exporting a wrong graph.
"""

import json
from pathlib import Path

import numpy as np
import torch

from .rope import rope_table

FORMAT_VERSION = 1


class UnsupportedOperation(Exception):
    pass


class _Exporter:
    def __init__(self, name):
        self.name = name
        self.tensors = []
        self.ops = []
        self.weights = []
        self.weight_bytes = 0
        self.weight_ids = {}  # So a weight used twice is stored once.

    def tensor(self, name, kind, shape):
        self.tensors.append(
            {"name": name, "kind": kind, "dtype": "f32", "shape": [int(s) for s in shape]}
        )
        return len(self.tensors) - 1

    def weight(self, name, value):
        if name not in self.weight_ids:
            value = value.detach().cpu().to(torch.float32).contiguous()
            self.weight_ids[name] = self.tensor(name, "weight", value.shape)
            self.tensors[-1]["offset"] = self.weight_bytes
            # Matrices that came from bf16 go back to it, but only if nothing is lost.
            half = value.to(torch.bfloat16)
            if value.dim() >= 2 and torch.equal(half.to(torch.float32), value):
                self.tensors[-1]["dtype"] = "bf16"
                data = half.view(torch.int16).numpy().astype("<i2").tobytes()
            else:
                data = value.numpy().astype("<f4").tobytes()
            data += bytes(-len(data) % 4)  # So that the next weight starts on a whole word.
            self.weights.append(data)
            self.weight_bytes += len(data)
        return self.weight_ids[name]

    def op(self, op_type, inputs, name, shape, /, **attributes):
        output = self.tensor(name, "intermediate", shape)
        self.ops.append(
            {"type": op_type, "inputs": inputs, "output": output, "attributes": attributes}
        )
        return output


def _convert(exporter, node, value_of, weight_of, weight_name):
    """Adds the operations for one torch node and returns its output tensor id."""
    kind = node.target.name().removeprefix("aten::") if hasattr(node.target, "name") else ""
    args = list(node.args)
    shape = node.meta["val"].shape
    name = node.name

    def operand(argument):
        # A plain number becomes a one-element weight, which then broadcasts.
        if isinstance(argument, (int, float)):
            return exporter.weight(f"constant_{float(argument)!r}", torch.tensor([float(argument)]))
        return value_of(argument)

    if kind == "linear":
        # y = x W^T + b. The transpose is done here, once, rather than on the GPU.
        x, w = args[0], args[1]
        bias = args[2] if len(args) > 2 else None
        transposed = exporter.weight(f"{weight_name(w)}.T", weight_of(w).T)
        product = f"{name}_matmul" if bias is not None else name
        result = exporter.op("MatMul", [value_of(x), transposed], product, shape)
        if bias is not None:
            result = exporter.op("Add", [result, value_of(bias)], name, shape)
        return result
    if kind == "matmul":
        return exporter.op("MatMul", [value_of(args[0]), value_of(args[1])], name, shape)
    if kind in ("add.Tensor", "mul.Tensor"):
        if node.kwargs.get("alpha", 1) != 1:
            raise UnsupportedOperation(f"{name}: add with alpha is not supported")
        op_type = "Add" if kind.startswith("add") else "Mul"
        return exporter.op(op_type, [operand(args[0]), operand(args[1])], name, shape)
    if kind == "gelu":
        approximate = node.kwargs.get("approximate", "none")
        return exporter.op("GELU", [value_of(args[0])], name, shape, approximate=approximate)
    if kind == "softmax.int":
        axis = args[1] if args[1] < 0 else args[1] - len(shape)
        return exporter.op("Softmax", [value_of(args[0])], name, shape, axis=axis)
    if kind == "rms_norm":
        x, normalized = args[0], args[1]
        scale = args[2] if len(args) > 2 else None
        eps = args[3] if len(args) > 3 else None
        if len(normalized) != 1 or scale is None:
            raise UnsupportedOperation(f"{name}: RMSNorm needs a scale over the last dimension")
        # PyTorch falls back to the smallest float step when eps is not given.
        eps = float(torch.finfo(torch.float32).eps if eps is None else eps)
        return exporter.op("RMSNorm", [value_of(x), value_of(scale)], name, shape, eps=eps)
    if kind == "mlc::rope":
        base, (positions, size) = float(args[1]), shape[-2:]
        # Layers with the same base share one table.
        table = exporter.weight(
            f"rope_{base:g}_{positions}x{size}", rope_table(positions, size, base)
        )
        return exporter.op("RoPE", [value_of(args[0]), table], name, shape, base=base)
    if kind in ("reshape", "view"):
        # The recorded output shape already has any -1 filled in.
        return exporter.op("Reshape", [value_of(args[0])], name, shape, shape=[int(s) for s in shape])
    if kind in ("transpose.int", "permute"):
        rank = len(shape)
        perm = list(range(rank))
        if kind == "permute":
            perm = [d % rank for d in args[1]]
        else:
            a, b = args[1] % rank, args[2] % rank
            perm[a], perm[b] = perm[b], perm[a]
        return exporter.op("Transpose", [value_of(args[0])], name, shape, perm=perm)
    raise UnsupportedOperation(f"{name}: '{node.target}' is not one of the supported operations")


def _as_tuple(inputs):
    return inputs if isinstance(inputs, tuple) else (inputs,)


def export_graph(model, example, name):
    """Returns (model.json as a dict, list of the weights' bytes in file order)."""
    model = model.eval()
    program = torch.export.export(model, _as_tuple(example))
    signature = program.graph_signature
    names = {
        **signature.inputs_to_parameters,
        **signature.inputs_to_buffers,
        **signature.inputs_to_lifted_tensor_constants,  # Tensors kept as plain attributes.
    }
    values = {**program.state_dict, **program.constants}

    exporter = _Exporter(name)
    ids = {}

    def weight_name(node):
        if node.name not in names:
            raise UnsupportedOperation(f"{node.name} must be a parameter of the model")
        return names[node.name]

    def weight_of(node):
        return values[weight_name(node)]

    def value_of(node):
        if not isinstance(node, torch.fx.Node):
            raise UnsupportedOperation(f"expected a tensor, got {node!r}")
        if node.name in names:
            return exporter.weight(names[node.name], weight_of(node))
        return ids[node.name]

    for node in program.graph.nodes:
        if node.op == "placeholder":
            if node.name in names:
                continue  # Weights are added when first used, in the layout that use needs.
            if node.meta["val"].dtype != torch.float32:
                raise UnsupportedOperation(f"input {node.name} must be a 32-bit float tensor")
            ids[node.name] = exporter.tensor(node.name, "input", node.meta["val"].shape)
        elif node.op == "call_function":
            ids[node.name] = _convert(exporter, node, value_of, weight_of, weight_name)
        elif node.op == "output":
            results = [value_of(result) for result in node.args[0]]
            if results != sorted(set(results)):
                # The bundle lists outputs in the order they are computed.
                raise UnsupportedOperation("outputs must differ and be in the order computed")
            for result in node.args[0]:
                if exporter.tensors[value_of(result)]["kind"] != "intermediate":
                    raise UnsupportedOperation("an output must be computed by the model")
                exporter.tensors[ids[result.name]]["kind"] = "output"
        else:
            raise UnsupportedOperation(f"graph node '{node.op}' is not supported")

    document = {
        "format_version": FORMAT_VERSION,
        "name": name,
        "tensors": exporter.tensors,
        "ops": exporter.ops,
    }
    return document, exporter.weights


def _dump(document):
    """One tensor or operation per line, so diffs and eyes can follow it."""
    lines = ["{", f'"format_version": {document["format_version"]},']
    lines.append(f'"name": {json.dumps(document["name"])},')
    for key, end in (("tensors", ","), ("ops", "")):
        rows = ",\n".join("  " + json.dumps(row, ensure_ascii=False) for row in document[key])
        lines.append(f'"{key}": [\n{rows}\n]{end}')
    return "\n".join(lines + ["}"]) + "\n"


def export_model(model, example, directory, name, samples=None):
    """Writes model.json, weights.bin, and reference inputs and outputs.

    `example` is one input tensor, or a tuple of them. `samples` is a list of
    inputs shaped like `example`. PyTorch's answers for them are saved so the
    compiled model can be compared against them.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    document, weights = export_graph(model, example, name)
    (directory / "model.json").write_text(_dump(document), encoding="utf-8")
    with open(directory / "weights.bin", "wb") as file:
        for data in weights:
            file.write(data)

    samples = [_as_tuple(s) for s in ([example] if samples is None else samples)]
    with torch.no_grad():
        outputs = [_as_tuple(model(*sample)) for sample in samples]
    for file_name, rows in (("inputs.bin", samples), ("expected.bin", outputs)):
        with open(directory / file_name, "wb") as file:
            for tensor in (tensor for row in rows for tensor in row):
                file.write(tensor.detach().cpu().contiguous().numpy().astype("<f4").tobytes())
    return document
