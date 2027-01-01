#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
set -eu
cd /tmp
for f in /apps/{openmm*,numpy*,scipy*,astra*}.whl; do
    python3 -m zipfile -e "$f" /tmp/pkg
done
export PYTHONPATH=/tmp/pkg OPENMM_PLUGIN_DIR=/tmp/pkg/OpenMM.libs/lib/plugins
export LD_LIBRARY_PATH=/tmp/pkg/OpenMM.libs/lib:$LD_LIBRARY_PATH
export ZLUDA_CC=8.0
timeout 60 /apps/lmp -var style lj/cut -in /science/in.lj > cpu.log
timeout 60 /apps/lmp -pk gpu 1 neigh no -var style lj/cut/gpu -in /science/in.lj > gpu.log
grep -E 'Device 0:|Average split:' gpu.log
python3 - <<'PY'
import numpy as np
def read(path):
    with open(path) as f:
        lines = f.readlines()
    start = next(i for i,line in enumerate(lines) if "TotEng" in line)
    return np.loadtxt(lines[start+1:start+6])
cpu, gpu = read("cpu.log"), read("gpu.log")
np.testing.assert_array_equal(cpu[:,0], [0,5,10,15,20])
np.testing.assert_allclose(cpu, gpu, atol=1e-5, rtol=0, equal_nan=False)
print("LAMMPS max total energy difference", abs(cpu[:,-1]-gpu[:,-1]).max())
PY
failed=0
for app in openmm astra-cpu; do
    echo "=== $app ==="
    timeout -k 3 90 python3 -u /science/apps.py "$app" || failed=1
done
unset ZLUDA_CC
# Exercise the real OCI config rewrite inside this disposable container.
# Docker already supplied the mounts and GPU. A no-op runc prevents nesting.
ln -s /usr/local/cuda/bin/{nvdisasm,cuobjdump,ptxas} /hook/bin/
ln -s /apps/lib/{texture.so,libcuda.so.1} /hook/
ln -s libcuda.so.1 /hook/libcuda.so
sha256sum /hook/bin/rcd-het > /hook/version
mkdir /tmp/bundle
ln -s /bin/true /usr/bin/runc
python3 - <<'PY'
import json, os
spec = dict(process=dict(args=["python3"], env=["LD_LIBRARY_PATH=" + os.environ["LD_LIBRARY_PATH"]]),
            mounts=[], linux=dict(resources={}))
with open("/tmp/bundle/config.json", "w") as f:
    json.dump(spec, f)
PY
/apps/radeon-cuda-runtime create --bundle /tmp/bundle astra
python3 - <<'PY'
import json, os, subprocess
with open("/tmp/bundle/config.json") as f:
    spec = json.load(f)
env = os.environ.copy()
env.update(line.split("=", 1) for line in spec["process"]["env"])
assert "/hook/texture.so" in env["LD_PRELOAD"].split(":")
subprocess.run(["/bin/true"], env=dict(env, LD_BIND_NOW="1"), check=True)
subprocess.run(["nvcc", "-std=c++17", "--cudart", "shared", "-arch=compute_80", "-code=compute_80",
                "/science/tex3d.cu", "-o", "/tmp/tex3d"], check=True)
subprocess.run(["timeout", "90", "/tmp/tex3d"], env=env, check=True)
cases = [("/science/apps.py", "astra"), ("/texture_apps.py", "astra")]
cases.extend(("/science/ct3d.py", str(n)) for n in (32, 128, 256))
cases.extend(("/science/cone.py", str(n)) for n in (64, 128, 256, 512))
for probe, arg in cases:
    print("=== ASTRA CUDA", probe, arg, "===", flush=True)
    subprocess.run(["timeout", "-k", "4", "360", "python3", "-u", probe, arg],
                   env=env, check=True)
PY
exit "$failed"
