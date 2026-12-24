# Official Isaac Sim headless smoke test

With the `radeon-cuda` runtime registered in Docker and the NVIDIA Isaac Sim
EULA accepted, run from this directory in PowerShell:

```powershell
$env:ACCEPT_EULA = 'Y'
docker compose --profile isaac run --rm smoke
```

This manual test uses the stock NGC 6.0.1 image. It prints the CUDA device
name, checks a Warp kernel's results on the host, and advances a falling USD
rigid body for 120 Kit updates. Look for both `Warp CUDA kernel passed` and
`Isaac Sim physics smoke passed` in the output.

On Docker Desktop with WSL2 and a Radeon AI PRO R9700, both checks passed.
Kit also reported Vulkan GPU device creation failure and missing PhysX CUDA
kernels. The falling-body check covers simulation stepping. GPU PhysX,
RTX rendering, and camera output are outside the verified capabilities.
