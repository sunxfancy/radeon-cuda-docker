# SPDX-License-Identifier: MPL-2.0
"""Check the Qwen benchmark logs and print a short speed summary.

tests/integration/test.ps1 runs this after the full Qwen suite:
    ./tests/integration/test.ps1 -Suite qbench

To summarize existing logs again, from any directory, without a GPU:
    python tools/summarize_qbench.py

Reads four logs from .local/: bench-fp16-flash.log, bench-fp16-math.log,
bench-bf16-flash.log and bench-bf16-math.log. All four are required.
Writes .local/qbench-summary.json with these values for each run:
    first_s, median_s   time of iteration 0, and median of iterations 1-3
    peak_mib            highest PyTorch CUDA memory in iterations 1-3
    tokens, tokens_s    generated token IDs and generation speed
    loss                training loss of each step

Fails if a log is incomplete or names another GPU, generated tokens vary,
the training loss does not fall, or flash and math produce different tokens
at the same precision. Set RCD_EXPECT_GPU to part of the device name when
testing a GPU other than the R9700. QBENCH.md in tests/integration/pytorch
explains how the measurements are made.
"""
import argparse
import json
import os
import math
from pathlib import Path
import re
from statistics import median


def summarize(path):
    """Validate one log and return its measurements. Raise ValueError if invalid."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if "QBENCH PASS" not in lines or not any((os.getenv("RCD_EXPECT_GPU") or "R9700") in line for line in lines):
        raise ValueError(f"incomplete GPU run {path}")
    result = {}
    for op in ("GEN", "PREFILL", "TRAIN"):
        # Each row: OP iteration seconds peak_MiB [token IDs and text, or loss]
        rows = [line.split(maxsplit=4) for line in lines if line.startswith(op+" ")]
        if [row[1] for row in rows] != list("0123"):
            raise ValueError(f"missing {op} samples in {path}")
        times = [float(row[2]) for row in rows]
        peaks = [float(row[3]) for row in rows]
        if not all(math.isfinite(x) and x>0 for x in times+peaks):
            raise ValueError(f"bad measurement in {path}")
        # Iteration 0 includes translation and warm-up, so it is reported separately.
        result[op] = dict(first_s=times[0], median_s=median(times[1:]), peak_mib=max(peaks[1:]))
        if op == "GEN":
            ids = [json.loads(re.match(r"\[[0-9, ]+\]", row[4])[0]) for row in rows]
            if any(x != ids[0] or len(x) != 8 for x in ids):
                raise ValueError(f"unstable generation in {path}")
            result["tokens"] = ids[0]
            result["tokens_s"] = 8/result[op]["median_s"]
        if op == "TRAIN":
            result["loss"] = [float(row[4]) for row in rows]
            if not all(map(math.isfinite,result["loss"])) or result["loss"][-1]>=result["loss"][0]:
                raise ValueError(f"training failed in {path}")
    return result


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    root = Path(__file__).resolve().parents[1]/".local"
    results = {}
    for precision in ("fp16","bf16"):
        for mode in ("flash","math"):
            key = precision+"-"+mode
            results[key] = summarize(root/f"bench-{key}.log")
        if results[precision+"-flash"]["tokens"] != results[precision+"-math"]["tokens"]:
            raise ValueError(f"{precision} backend prediction mismatch")
    (root/"qbench-summary.json").write_text(json.dumps(results,indent=2))
    for name,r in results.items():
        print(name, round(r["tokens_s"],2), "tokens/s", r["TRAIN"])
