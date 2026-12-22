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


def run(model_dir, bundle_dir, options=()):
    """Compiles an exported model, runs it, and fails if an answer is wrong."""
    _call(MLC, "compile", model_dir, bundle_dir, *options)
    return _call(
        MLC_RUN, bundle_dir, model_dir / "inputs.bin", model_dir / "expected.bin", "--validate"
    )


def export_all(cases, directory):
    """Exports many cases, given as {name: (model, inputs)}, to `directory`/name/model."""
    for name, (model, inputs) in cases.items():
        export_model(model, inputs, Path(directory) / name / "model", name)


def run_all(names, directory, bundle="bundle", options=()):
    """Runs exported cases side by side and reports every failure, not just the first.

    `options` are passed to the compiler, which writes to `directory`/name/`bundle`.
    """
    folders = {name: Path(directory) / name for name in names}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            name: pool.submit(run, folder / "model", folder / bundle, options)
            for name, folder in folders.items()
        }
    problems = [f"{name}: {f.exception()}" for name, f in futures.items() if f.exception()]
    assert not problems, "\n".join(problems)
