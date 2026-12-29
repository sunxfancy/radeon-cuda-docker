# SPDX-License-Identifier: MPL-2.0
"""Recalculate median throughput and check paired measurements. Python 3.10+."""

import argparse
import ast
import csv
import math
import sys
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument(
    "--suite", choices=["core", "stream", "framework", "all"], default="all"
)
args = parser.parse_args()
rows = []


def read(name):
    path = args.directory / (name + ".txt")
    if path.with_suffix(".txt.pending").exists():
        raise ValueError(f"Unfinished run for {name}")
    return path.read_text(encoding="utf-8-sig", errors="replace").splitlines()


def middle(values, count=9):
    if len(values) != count or not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError(f"Expected {count} positive samples: {values}")
    return median(values)


def add(name, unit, native, cuda):
    ratio = cuda / native if unit in ("TFLOP/s", "GB/s", "token/s") else native / cuda
    rows.append([name, unit, round(native, 5), round(cuda, 5), round(100 * ratio, 2)])


def core():
    for group, keys in [
        (
            "gemm",
            [
                dtype + str(n)
                for dtype in ("fp16", "bf16", "fp32")
                for n in (1024, 4096)
            ],
        ),
        ("fft", ["fft512", "fft4096"]),
    ]:
        lines = read(group)
        for key in keys:
            (line,) = [x for x in lines if x.startswith(key + " ")]
            left, right = ast.literal_eval(line.split(maxsplit=3)[3])
            add(key, "us" if group == "fft" else "TFLOP/s", middle(left), middle(right))
    lines = read("micro")
    for key, label in [
        ("tiny0", "launch-batched"),
        ("tiny1", "launch-sync"),
        ("reduce2", "SHOC-reduction"),
    ]:
        add(
            label,
            "us",
            *[
                middle(
                    [float(x.split()[2]) for x in lines if x.startswith(f"{key} {i} ")]
                )
                for i in range(2)
            ],
        )


def stream():
    lines = read("stream")
    for name in ("copy", "mul", "add", "triad", "nstream", "compute"):
        pos = lines.index(name + "_kernel")
        divisor = 1000 if name == "compute" else 1
        add(
            name,
            "TFLOP/s" if divisor == 1000 else "GB/s",
            *[
                middle(list(map(float, lines[pos + i].split()))) / divisor
                for i in (1, 2)
            ],
        )


def operators(name):
    lines = read(name)
    errors = [float(x.split()[1]) for x in lines if x.startswith("error ")]
    direct = name == "direct"
    if (len(errors) < 4 if direct else len(errors) != 8) or not all(
        0 <= x < 0.002 for x in errors
    ):
        raise ValueError(f"{name} attention errors: {errors}")
    if name == "adapter" and "flash calls [4332, 0]" not in lines:
        raise ValueError("Missing AOTriton operator calls")
    return {
        x.split()[0]: middle(
            ast.literal_eval(x.split(" us ")[1].rsplit(" ", 1)[0]), 7 if direct else 9
        )
        for x in lines
        if " us [" in x
    }


def model(name):
    lines = read(name + "-qwen")
    if name == "cuda" and "flash calls [7800, 0]" not in lines:
        raise ValueError("Missing AOTriton model calls")
    runs = [x.split(maxsplit=4) for x in lines if x.startswith("qwen ")]
    if (
        [r[1] for r in runs] != list("01234")
        or len({r[4] for r in runs}) != 1
        or len(ast.literal_eval(runs[0][4])) != 65
    ):
        raise ValueError(f"Invalid or inconsistent {name} decode")
    return (
        middle([float(r[2]) for r in runs[1:]], 4),
        middle([float(r[3]) for r in runs[1:]], 4),
        runs[0][4],
    )


def framework():
    native, adapter = map(operators, ("native", "adapter"))
    if len(native) != 12 or native.keys() != adapter.keys():
        raise ValueError("Incomplete PyTorch measurements")
    for key in native:
        add(key, "us", native[key], adapter[key])
    if args.suite == "all":
        direct = operators("direct")
        for key in ("sdpa-128x128", "sdpa-512x512"):
            add("direct-" + key, "us", native[key], direct[key])
    w, c = map(model, ("native", "cuda"))
    if w[2] != c[2]:
        raise ValueError("Token mismatch")
    add("prefill", "ms", w[0], c[0])
    add("decode", "token/s", w[1], c[1])


for fn in (stream, core, framework):
    if args.suite in ("all", fn.__name__):
        fn()
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["test", "unit", "ROCm", "CUDA", "relative throughput %"])
out.writerows(rows)
