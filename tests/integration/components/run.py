# SPDX-License-Identifier: MPL-2.0
"""Exercise component selection and cache reuse in one CUDA image on a real GPU."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("manifest", type=Path)
parser.add_argument(
    "--torch", action="store_true", help="Exercise the local CUDA 13 PyTorch image"
)
parser.add_argument(
    "--dnn",
    action="store_true",
    help="Also provision MIOpen and run a cuDNN convolution",
)
parser.add_argument(
    "--platform",
    choices=["linux", "wsl2"],
    default="wsl2" if sys.platform == "win32" else "linux",
)
opts = parser.parse_args()
folder = Path(__file__).resolve().parent
image = "rcd-lab/probes:dev"
subprocess.run(
    ["docker", "build", "--network=none", "-t", image, str(folder)], check=True
)


def probe(program, args, expected, *markers, app=image, extra=()):
    p = subprocess.run(
        [
            sys.executable,
            str(folder.parents[2] / "tools/rcd_components.py"),
            "--manifest",
            str(opts.manifest),
            "--platform",
            opts.platform,
            "--cache",
            cache,
            *args,
            app,
            program,
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    output = p.stdout + p.stderr
    print(output, flush=True)
    if p.returncode != expected or not all(m in output for m in markers):
        raise SystemExit(
            f"{program} failed: expected {expected} and {markers}, got {p.returncode}"
        )


with tempfile.TemporaryDirectory() as cache:
    probe("/base", [], 0, "BLAS=absent", "result=42", "mount hook,rcd")
    probe("/linked", [], 0, "ELF dependencies", "BLAS=present", "result=42")
    probe("/dynamic", [], 4, "late library request", "not replaying")
    probe("/dynamic", [], 0, "plan cache hit", "BLAS=present", "result=42")
    probe(
        "/dynamic",
        ["--refresh", "--retry"],
        0,
        "retrying",
        "BLAS=absent",
        "BLAS=present",
        "result=42",
    )
    probe("/base", [], 0, "plan cache hit", "BLAS=absent", "result=42")
    if opts.dnn:
        probe(
            "/dnn-test",
            ["--retry"],
            0,
            "BLAS=absent DNN=absent",
            "late library request",
            "retrying",
            "BLAS=present DNN=present",
            "cuDNN result=11,22,33,44",
        )
        probe(
            "/dnn-test",
            [],
            0,
            "plan cache hit",
            "BLAS=present DNN=present",
            "cuDNN result=11,22,33,44",
        )
        # Previously used components must not leak into other commands.
        probe("/linked", [], 0, "plan cache hit", "BLAS=present", "result=42")
        probe("/base", [], 0, "plan cache hit", "BLAS=absent", "result=42")

    if opts.torch:
        torch_image = "pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime"
        matrix = (
            "-c",
            "import torch; x=torch.ones((16,16),device='cuda'); print('matrix=', (x@x)[0,0].item())",
        )
        for args, marker in [
            (["--retry"], "late library request ['blas']"),
            ([], "plan cache hit"),
        ]:
            probe(
                "python",
                args,
                0,
                marker,
                "mount blas,hook,rcd",
                "matrix= 16.0",
                app=torch_image,
                extra=matrix,
            )
