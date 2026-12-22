"""Exports a PyTorch model, compiles it, runs it on the GPU and compares.

Set MLC_DEVICE to an Android device's serial number (see: adb devices) to run on
its GPU instead of this computer's. scripts/device_tests.sh does that.
"""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from mlc_export.export import export_model  # noqa: E402

MLC = os.environ.get("MLC", ROOT / "build/compiler/mlc")
MLC_RUN = os.environ.get("MLC_RUN", ROOT / "build/runtime/mlc_run")

DEVICE = os.environ.get("MLC_DEVICE")
REMOTE = "/data/local/tmp/mlc/tests"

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
    if DEVICE:
        problems = _run_on_device(folders, Path(directory), bundle, options)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                name: pool.submit(run, folder / "model", folder / bundle, options)
                for name, folder in folders.items()
            }
        problems = [f"{name}: {f.exception()}" for name, f in futures.items() if f.exception()]
    assert not problems, "\n".join(problems)


def _run_on_device(folders, directory, bundle, options):
    """Compiles here, then sends and runs every case in one go. Returns the problems."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(
            lambda folder: _call(MLC, "compile", folder / "model", folder / bundle, *options),
            folders.values(),
        ))

    package = directory / f"device_{bundle}"
    shutil.rmtree(package, ignore_errors=True)
    for name, folder in folders.items():
        shutil.copytree(folder / bundle, package / name)
        for file in ("inputs.bin", "expected.bin"):
            shutil.copy(folder / "model" / file, package / name)
    shutil.copy(MLC_RUN, package / "mlc_run")
    # The validation layer is not installed on devices, so there is no --validate.
    (package / "run.sh").write_text(
        f"cd {REMOTE}\nchmod 755 mlc_run\n"
        + "".join(
            f"./mlc_run {name} {name}/inputs.bin {name}/expected.bin 2>&1; echo '{name} exit '$?\n"
            for name in folders
        )
    )
    adb = ["adb", "-s", DEVICE]
    _call(*adb, "shell", f"rm -rf {REMOTE} && mkdir -p {REMOTE}")
    _call(*adb, "push", f"{package}/.", REMOTE)
    output = _call(*adb, "shell", "sh", f"{REMOTE}/run.sh")
    _call(*adb, "shell", "rm", "-rf", REMOTE)
    passed = {line.split()[0] for line in output.splitlines() if line.endswith(" exit 0")}
    return [] if passed == set(folders) else [f"{len(folders) - len(passed)} failed:", output]
