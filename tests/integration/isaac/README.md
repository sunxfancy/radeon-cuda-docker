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

On Docker Desktop with WSL2 and a Radeon AI PRO R9700, the Warp and
falling-body checks passed. Kit's default renderer failed to create a GPU
device and PhysX reported missing kernels in that run.

## Manual Storm Vulkan camera test

From this directory in PowerShell 7, with the NVIDIA EULA accepted:

```powershell
$env:ACCEPT_EULA = 'Y'
./storm/run.ps1
```

The runner uses the registered `radeon-cuda` runtime and an ephemeral
`nvcr.io/nvidia/isaac-sim:6.0.1` container. It mounts the host AMD WSL driver
directories read-only. On the first run it downloads pinned build inputs.
The container installs build dependencies from Ubuntu and compiles OpenUSD
25.11's HgiVulkan against the image's USD libraries. This requires network
access even with the build inputs cached. The process selects HgiVulkan for
the bundled HdStorm renderer and uses Mesa Dozen to reach the GPU through
WSL. The offscreen backend skips the X11 presentation check.

The test renders two spheres from a USD camera, maps a 256×256 RGBA16F
color attachment, checks for both object colors, then moves the same camera
and checks the displacement in pixels. The first view is saved to
`.local/isaac-storm/output/storm-vulkan.png` in the checkout. Use
`-WorkDir <directory>` to choose a different cache and output location.
This entry point runs independently of Compose and CI.

This covers OpenUSD Storm rasterization. Kit RTX, Replicator RGB and
ray tracing require separate validation.

### R9700 validation

Two fresh official containers each exited with status 0 and produced
byte-identical PNGs. Moving the camera 0.5 scene units displaced the blue
sphere by 28.51 pixels. The original view matched the D3D12 control at
99.45% of RGB pixel locations. Mesa also logged a device-creation error
during enumeration. Both runs subsequently selected the discrete R9700
and read the color attachment successfully.

![R9700 Storm Vulkan camera readback](storm/r9700-camera.png)
