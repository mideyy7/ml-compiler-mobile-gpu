#!/usr/bin/env python3
"""Counts how far our values are from PyTorch's, as CSV.

Usage: scripts/error_histogram.py ACTUAL.bin EXPECTED.bin

Both files hold 32-bit floats. The bins cover absolute errors in quarter powers
of ten. The first bin, from 0 to 1e-8, also holds the values that are identical.
"""

import math
import sys
from array import array

LOWEST, HIGHEST, STEPS = -8, 0, 4


def read(path):
    values = array("f")
    with open(path, "rb") as file:
        values.frombytes(file.read())
    return values


actual, expected = read(sys.argv[1]), read(sys.argv[2])
if len(actual) != len(expected):
    raise SystemExit(f"{len(actual)} values against {len(expected)}")

edges = [10 ** (LOWEST + i / STEPS) for i in range((HIGHEST - LOWEST) * STEPS + 1)]
counts = [0] * (len(edges) + 1)
for a, b in zip(actual, expected):
    error = abs(a - b)
    if not math.isfinite(error) or error >= edges[-1]:
        counts[-1] += 1
    elif error < edges[0]:
        counts[0] += 1
    else:
        counts[min(int((math.log10(error) - LOWEST) * STEPS) + 1, len(edges) - 1)] += 1

print("error_from,error_to,count")
for low, high, count in zip([0.0, *edges], [*edges, math.inf], counts):
    print(f"{low:.4g},{high:.4g},{count}")
