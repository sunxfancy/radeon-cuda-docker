# SPDX-License-Identifier: MPL-2.0
"""Install TensorRT 10.8 inside a temporary test container.

Do not run this on the host. tests/integration/tensorrt/test-trt-build.ps1
mounts it into a PyTorch container and runs it there:
    ./tests/integration/tensorrt/test-trt-build.ps1 -ResNet18
    docker exec CONTAINER python -u /fetch_trt108.py

The container needs Python 3.11+ with pip, network access and an empty
writable /trt. The test uses a 10 GB tmpfs. The 3.1 GB wheel is downloaded
in parallel, checked against a fixed SHA-256 and unpacked into /trt. The
Python bindings are then installed there too. Add /trt to PYTHONPATH and
/trt/tensorrt_libs to LD_LIBRARY_PATH to use them.

Downloads are not resumed. If /trt/full.whl exists, the script stops. Start
a new container to try again.
"""
import argparse
import hashlib
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

# The URL, digest and size describe the same file. Update them together.
url = ("https://pypi.nvidia.com/tensorrt-cu12-libs/"
       "tensorrt_cu12_libs-10.8.0.43-py2.py3-none-manylinux_2_28_x86_64.whl")
digest = "aed2af55168297ebbf0de666fb2cef6bbab0dd64c516f390d406a81f8cbdbffe"
size = 3100447217
chunk = 4*1024*1024
dest = Path("/trt/full.whl")


def fetch(start):
    """Download one range and write it at the same offset in the wheel."""
    end = min(size, start+chunk)-1
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=40) as response:
                if response.status != 206:
                    raise OSError("range request failed")
                data = response.read()
                if len(data) != end-start+1:
                    raise OSError("incomplete chunk")
            with dest.open("r+b") as f:
                f.seek(start)
                f.write(data)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2)


dest.touch(exist_ok=False)
with ThreadPoolExecutor(max_workers=32) as pool:
    for i, _ in enumerate(pool.map(fetch, range(0,size,chunk))):
        if i % 30 == 0:
            print("downloaded chunks", i+1)
with dest.open("rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest() != digest:
        raise ValueError("TensorRT checksum mismatch")
with zipfile.ZipFile(dest) as wheel:
    for item in wheel.namelist():
        # Skip the libraries for building Windows engines to save space.
        if "_win.so" not in item:
            wheel.extract(item, dest.parent)
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir",
                       "--no-compile", "--no-deps", "--target", "/trt",
                       "tensorrt-cu12-bindings==10.8.0.43"])
