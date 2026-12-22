"""Exports Gemma 3 270M with the official weights.

Usage: python3 -m mlc_export.gemma_export REFERENCE.json OUTPUT_DIR [--layers N]

REFERENCE.json comes from gemma_reference.py. PyTorch's scores for the token
after each of its prompts are saved for comparison. With --layers, only the
first N layers are exported, and the output is what comes out of the last one.
The weights keep Google's licence, so OUTPUT_DIR must not be committed.
"""

import argparse
import json

import torch

from .export import export_model
from .gemma import Gemma, GemmaConfig
from .gemma_reference import MODEL


class FirstLayers(torch.nn.Module):
    def __init__(self, model, count):
        super().__init__()
        self.layers, self.mask = model.layers[:count], model.mask

    def forward(self, embeddings):
        for layer in self.layers:
            embeddings = layer(embeddings, self.mask)
        return embeddings


def load_gemma():
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    weights = load_file(hf_hub_download(MODEL, "model.safetensors"))
    return Gemma(GemmaConfig()).load_hugging_face(weights).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("output")
    parser.add_argument("--layers", type=int)
    arguments = parser.parse_args()

    with open(arguments.reference, encoding="utf-8") as file:
        prompts = [row["tokens"] for row in json.load(file)["prompts"]]
    model = load_gemma()
    samples = [model.inputs(tokens) for tokens in prompts]
    name = "gemma_3_270m"
    if arguments.layers:
        model = FirstLayers(model, arguments.layers)
        samples = [(embeddings,) for embeddings, _ in samples]
        name += f"_first_{arguments.layers}"
    document = export_model(model, samples[0], arguments.output, name, samples)
    print(f"{name}: {len(document['ops'])} operations")


if __name__ == "__main__":
    main()
