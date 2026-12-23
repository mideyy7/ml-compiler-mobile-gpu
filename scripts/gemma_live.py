#!/usr/bin/env python3
"""Shows Gemma's text as the GPU writes it, on this computer or an Android device.

Usage: scripts/gemma_live.py [-s SERIAL] [--prompt I] [--record FILE] BUNDLE_DIR...

Runs the prompt at index I of reference.json once with each bundle, one after the
other. With -s the bundles are sent to that device first, where Gemma runs on its
own, so that a loose cable cannot stop it. --record saves what was shown as JSON,
with the time every token took on the device, so that a video can be made of it.
The bundles must hold the same weights, as every compilation of one model does.
Run scripts/gemma_laptop.sh once before this, which exports the model.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "models/gemma_3_270m/reference.json"
REMOTE = "/data/local/tmp/mlc/live"


def send(adb, bundles):
    def run(*arguments):
        subprocess.run([*adb, *arguments], check=True, stdout=subprocess.DEVNULL)

    runtime = ROOT / "build-android-arm64-v8a/runtime/gemma_generate"
    run("shell", f"rm -rf {REMOTE} && mkdir -p {REMOTE}")
    run("push", str(REFERENCE), str(runtime), str(bundles[0] / "weights.bin"), REMOTE)
    for i, bundle in enumerate(bundles):
        run("shell", f"mkdir {REMOTE}/{i} && ln -s ../weights.bin {REMOTE}/{i}/weights.bin")
        files = [str(f) for f in bundle.iterdir() if f.name != "weights.bin"]
        run("push", *files, f"{REMOTE}/{i}")
    run("shell", f"chmod 755 {REMOTE}/gemma_generate")


def lines_from_device(adb, bundle, options):
    """Starts Gemma on the device and yields its output, line by line."""
    command = f"./gemma_generate {bundle} reference.json {' '.join(options)}"
    start = f"cd {REMOTE} && (nohup sh -c '{command}; echo exit $?' >{bundle}.txt 2>&1 &)"
    subprocess.run([*adb, "shell", start], check=True)
    seen = 0
    while True:
        subprocess.run([*adb, "wait-for-device"], check=True)
        output = subprocess.run([*adb, "shell", f"cat {REMOTE}/{bundle}.txt"], capture_output=True, text=True)
        lines = output.stdout.split("\n")[:-1] if output.returncode == 0 else []
        yield from lines[seen:]
        seen = max(seen, len(lines))
        if lines and lines[-1].startswith("exit "):
            return
        time.sleep(0.2)


def lines_from_here(bundle, options):
    command = [str(ROOT / "build/runtime/gemma_generate"), str(bundle), str(REFERENCE), *options]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    for line in process.stdout:
        yield line.rstrip("\n")
    yield f"exit {process.wait()}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("-s", "--serial")
    parser.add_argument("--prompt", type=int, default=5)
    parser.add_argument("--record")
    arguments = parser.parse_args()

    from transformers import AutoTokenizer

    reference = json.loads(REFERENCE.read_text())
    tokenizer = AutoTokenizer.from_pretrained(reference["model"])
    prompt = reference["prompts"][arguments.prompt]["prompt"]
    adb = ["adb", "-s", arguments.serial]
    if arguments.serial:
        send(adb, arguments.bundles)

    runs = []
    for i, bundle in enumerate(arguments.bundles):
        options = ["--only", str(arguments.prompt), "--live"]
        lines = lines_from_device(adb, i, options) if arguments.serial else lines_from_here(bundle, options)
        print(f"\n== {bundle}\n> {prompt}")
        tokens, events, shown, result, seconds, status = [], [], "", "", 0.0, ""
        for line in lines:
            if line.startswith("+ "):
                _, token, milliseconds = line.split()
                seconds += float(milliseconds) / 1000
                tokens.append(int(token))
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                print(text[len(shown):], end="", flush=True)
                shown = text
                events.append({"seconds": round(seconds, 3), "milliseconds": float(milliseconds), "text": text})
            elif line.startswith("exit "):
                status = line
            elif ":" in line:
                result = line.strip()
        print(f"\n{result}")
        runs.append({"bundle": str(bundle), "prompt": prompt, "result": result, "events": events})
        if status != "exit 0":
            sys.exit(1)
    if arguments.serial:
        subprocess.run([*adb, "shell", f"rm -rf {REMOTE}"], check=True)
    if arguments.record:
        Path(arguments.record).write_text(json.dumps(runs, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
