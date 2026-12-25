# SPDX-License-Identifier: MPL-2.0
"""Detect missing hook entry points, leaked private helpers and build paths."""
from pathlib import Path
import re
import subprocess
import sys


def inspect(path, required, provider=None, soname=None):
    table = subprocess.check_output(["nm", "-D", "--defined-only", path], text=True)
    exports = {line.split()[-1] for line in table.splitlines() if line.strip()}
    missing = set(required) - exports
    private = {n for n in exports if n.startswith("rcd_") or n in {"stub801", "stream_redirect"}}
    if missing or private:
        raise SystemExit(f"{path}: missing {missing}, leaked {private}")
    dynamic = subprocess.check_output(["readelf", "-d", path], text=True)
    if "RPATH" in dynamic or "RUNPATH" in dynamic:
        raise SystemExit(f"{path}: build-time search path in runtime library")
    needed = re.findall(r"\(NEEDED\).*?\[(.*?)\]", dynamic)
    if (provider and provider not in needed) or any("/" in lib for lib in needed):
        raise SystemExit(f"{path}: unexpected dependencies {needed}")
    if soname and soname not in re.findall(r"\(SONAME\).*?\[(.*?)\]", dynamic):
        raise SystemExit(f"{path}: expected SONAME {soname}")
    print(f"{path.name}: {len(exports)} exported symbols")
    return exports


root = Path(sys.argv[1])
driver = inspect(root / "libcuda.so.1", [
    "cuModuleLoadData", "cuLibraryGetModule", "cuLibraryLoadFromFile",
    "cuGetProcAddress_v2", "cuStreamSynchronize_ptsz", "cuMemcpy2DAsync_v2",
    "cuMemAllocAsync", "cuGetErrorName", "cuOccupancyMaxActiveBlocksPerMultiprocessor",
    "cuMemAdvise", "cuGraphAddKernelNode_v2", "cuGraphAddMemcpyNode",
    "cuGraphAddMemsetNode", "cuModuleGetFunction", "rcdLoadKernel",
], "libnvcuda.so")
if "cuDeviceComputeCapability" in driver or "cuModuleUnload" in driver:
    raise SystemExit("experimental symbols in default driver")
inspect(root / "register.so", ["__cudaRegisterFatBinary", "__cudaRegisterFunction", "cudaLaunchKernel"])
inspect(root / "libcublas.so.12", ["cublasSetPointerMode_v2"], "libcublas.so", "libcublas.so.12")
inspect(root / "dnn.so", ["rcdMiAcquire", "rcdMiRelease"])
inspect(root / "dnn9.so", ["cudnnPoolingForward", "cudnnAddTensor"], "libcudnn64_9.so", "libcudnn.so.9")
