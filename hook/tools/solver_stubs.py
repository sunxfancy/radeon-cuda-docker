# SPDX-License-Identifier: MPL-2.0
"""Generate status-returning weak stubs for the selected CuPy wheel only."""
import pathlib
import re
import subprocess
import sys

table = subprocess.check_output(["nm", "-D", "--undefined-only", sys.argv[1]], text=True)
names = sorted(set(re.findall(r"\b(cusolver\w+)@libcusolver\.so\.11\b", table)))
if not {"cusolverDnCreate", "cusolverDnSgesvd", "cusolverDnDgesvd"} <= set(names):
    raise SystemExit("Expected a CUDA 12 CuPy cuSOLVER extension")
pathlib.Path(sys.argv[2]).write_text("".join(
    f"__attribute__((weak)) int {name}(void){{return 9;}}\n" for name in names
))
