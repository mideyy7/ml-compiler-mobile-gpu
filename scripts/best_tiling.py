#!/usr/bin/env python3
"""Prints the single tiling that makes Gemma's MatMuls fastest on a device.

Usage: scripts/best_tiling.py results/matmul/DEVICE.csv [--all]

Adds up each tiling's time over all of Gemma's MatMuls, from the times that
scripts/matmul_tune.sh measured. A tiling that gave a wrong answer for any matrix
is reported and never picked. --all lists every tiling, the fastest first.
"""

import csv
import re
import statistics
import sys
from collections import defaultdict

# How often one pass of Gemma does each MatMul. A single 1x128 by 128x640 is left out.
GEMMA = {
    "1x128x640x2048": 36,
    "1x128x2048x640": 18,
    "1x128x640x1024": 18,
    "1x128x1024x640": 18,
    "1x128x640x256": 36,
    "1x1x640x32768": 8,
    "4x128x256x128": 18,
    "4x128x128x256": 18,
}


def effective(tiling, shape):
    """The tile and workgroup left after the compiler trims them to the matrix.

    Must agree with matmul() in compiler/codegen/kernel.cpp.
    """
    if tiling == "naive":
        return tiling
    rows, columns, group_columns, group_rows = map(int, re.split("[x@]", tiling))
    _, output_rows, _, output_columns = map(int, shape.split("x"))
    rows, columns = min(rows, output_rows), min(columns, -(-output_columns // 4) * 4)
    return (rows, columns, min(group_columns, -(-output_columns // columns)),
            min(group_rows, -(-output_rows // rows)))


def gemma_times(path):
    """{tiling: milliseconds for all of Gemma's MatMuls}, by median over repeats."""
    samples = defaultdict(list)
    names = {}
    wrong = set()
    with open(path) as file:
        for row in csv.DictReader(file):
            if row["correct"] != "yes":
                print(f"{row['tiling']} was wrong for {row['shape']}", file=sys.stderr)
                wrong.add(row["tiling"])
            samples[row["shape"], effective(row["tiling"], row["shape"])].append(
                float(row["gpu_median_us"]) / 1000)
            names[row["tiling"]] = None
    return {
        name: sum(count * statistics.median(samples[shape, effective(name, shape)])
                  for shape, count in GEMMA.items())
        for name in names if name not in wrong
    }


if __name__ == "__main__":
    times = gemma_times(sys.argv[1])
    order = sorted(times, key=times.get)
    if "--all" in sys.argv:
        for name in order:
            print(f"{name:10} {times[name]:9.1f} ms")
    else:
        print(order[0])
