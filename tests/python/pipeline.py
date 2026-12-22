"""Exports a PyTorch model, compiles it, runs it on the GPU and compares."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from mlc_export.export import export_model  # noqa: E402

MLC = os.environ.get("MLC", ROOT / "build/compiler/mlc")
MLC_RUN = os.environ.get("MLC_RUN", ROOT / "build/runtime/mlc_run")

# Homebrew's validation layer needs help finding its library. This is set here
# because macOS removes DYLD variables on the way through some Python launchers.
ENVIRONMENT = dict(os.environ)
if sys.platform == "darwin":
    ENVIRONMENT["DYLD_FALLBACK_LIBRARY_PATH"] = os.environ.get("VULKAN_LIB_DIR", "/opt/homebrew/lib")


def _call(*command):
    command = [str(part) for part in command]
    done = subprocess.run(command, capture_output=True, text=True, env=ENVIRONMENT)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def run(directory, options=()):
    """Compiles and runs `directory`/model, which was exported before."""
    model_dir, bundle_dir = Path(directory) / "model", Path(directory) / "bundle"
    _call(MLC, "compile", model_dir, bundle_dir, *options)
    return _call(
        MLC_RUN, bundle_dir, model_dir / "inputs.bin", model_dir / "expected.bin", "--validate"
    )


def check_all(cases, directory, options=()):
    """Checks many cases, given as {name: (model, inputs)}, and reports every failure.

    `options` are passed to the compiler.

    PyTorch exports one at a time. Compiling and running happen side by side.
    """
    directory = Path(directory)
    for name, (model, inputs) in cases.items():
        export_model(model, inputs, directory / name / "model", name)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {name: pool.submit(run, directory / name, options) for name in cases}
    problems = [f"{name}: {f.exception()}" for name, f in futures.items() if f.exception()]
    assert not problems, "\n".join(problems)
