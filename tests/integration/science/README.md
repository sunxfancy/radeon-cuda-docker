# Scientific CUDA smoke tests

Run `./tests/integration/science/run.ps1` from PowerShell with Docker Desktop, WSL GPU access and the existing `rcd-wsl-721-zluda-caa2cea` volume. The launcher fetches pinned sources into .local and compiles them offline in nvidia/cuda:12.8.1-devel-ubuntu24.04. Each executable has a 120 s timeout. A failure returns a nonzero exit code.

R9700 via ZLUDA passed 18/18 using compute_80 PTX. This covers source builds only. It does not measure speed or validate SASS-only binaries.

- [PolyBench/GPU](https://github.com/sgrauerg/polybenchGpu/tree/5584aaa7d0be810ff5eb0b61c49fb64ecc81ba4c) passed 14 CPU comparisons across linear algebra, convolution, Jacobi and FDTD. The temporary copy sets dimensions to 256 and iteration macros to 10, checks CUDA calls and rejects nonfinite comparisons. Upstream tolerances range from 0.05% to 10.05% (FDTD), with a near-zero exemption.
- [CUDA Samples v12.8](https://github.com/NVIDIA/cuda-samples/tree/v12.8/Samples/5_Domain_Specific) passed BlackScholes (max absolute error 1.14e-5), binomialOptions (CPU/GPU L1 7.93e-7), fastWalshTransform (L2 1.02e-7) and quasirandomGenerator (both L1 values below 1e-6).

## Application tests

Run `./tests/integration/science/apps.ps1` from the repository root with the additional volumes `rcd-math-721` and `rcd-blas-721`. The launcher downloads and verifies source and Python 3.12 wheels, then builds and runs offline in Triton 24.12 (CUDA 12.6). It reuses .local/apps/lmp if present. Install Rust and Cargo in WSL. The driver build uses headers from nvidia/cuda:12.8.1-devel-ubuntu24.04. Cargo may download dependencies on the first build.

- OpenMM 8.6.1 hit an NVRTC architecture error at the default 8.5. With `ZLUDA_CC=8.0`, CUDA and Reference differed by at most 7.03e-6 nm in coordinates and 6.66e-5 kJ/mol in potential energy after 100 Verlet steps on a 64-particle harmonic chain.
- LAMMPS 22 Jul 2025 used the CUDA GPU package built for compute_80. The 864-atom NVE run used host neighbor lists and a GPU pair split of 1.0. Across five outputs over 20 steps, total energy per atom differed from CPU by at most 4e-7 LJ units.
- ASTRA Toolbox 2.6.0 passed 2D parallel-beam tests on the R9700. For a 64×64 disk and 180 angles, relative L2 differences from CPU were 1.22e-6 for projection and 0.0215 for filtered backprojection. Relative reconstruction errors against the disk were 0.0913 on GPU and 0.0830 on CPU. Five SIRT_CUDA iterations on a separate 32×32 square gave MSE 0.0303.
### Volume reconstruction and sampling

The [parallel](ct3d.py) and [full-circle cone](cone.py) scans use synthetic phantoms with a sphere and an offset box. Errors compare each reconstruction with its original phantom. View count and detector size vary with the grid, so these results do not rank the algorithms. The 512³ projection array alone requires 2.25 GiB in addition to volume storage, scratch space and host memory.

| Reconstruction | Grid | Views | Detector rows × columns | Relative L2 error |
| --- | --- | ---: | --- | ---: |
| SIRT3D_CUDA | 32³ | 48 | 32×48 | 0.20614 |
| SIRT3D_CUDA | 128³ | 192 | 128×192 | 0.19074 |
| SIRT3D_CUDA | 256³ | 384 | 256×384 | 0.18778 |
| FDK_CUDA | 64³ | 128 | 96×96 | 0.12529 |
| FDK_CUDA | 128³ | 256 | 192×192 | 0.09340 |
| FDK_CUDA | 256³ | 512 | 384×384 | 0.06721 |
| FDK_CUDA | 512³ | 1,024 | 768×768 | 0.04981 |

Parallel scans check zero-degree ray sums and projection mass (2% tolerance), with a 0.35 reconstruction limit after 20 SIRT iterations. Cone scans check projection dimensions and range, then require FDK error below 0.30.

These ASTRA 2.6.0 kernels use 2D and layered 2D textures. The [independent tex3D probe](tex3d.cu) tests point and eight-neighbor trilinear sampling on a 7×5×3 array with normalized and unnormalized coordinates, clamp, zero border, wrap, mirror and mixed addressing. The 1-, 2- and 4-channel FP32 cases each compare 6,144 samples against CPU. Maximum absolute errors were 9.54e-7, 3.82e-6 and 3.82e-6 respectively (tolerance 2e-5).

### Default runtime

The script builds the OCI launcher, driver, texture library and PTX worker from one checkout. It runs the launcher in a disposable container with a no-op in place of nested runc, then uses the generated default process environment for ASTRA. Docker supplies devices, math libraries and mounts. This does not change host registration or verify the complete installer. ASTRA uses the default reported capability 8.5 without the OpenMM override.

FP32 volume arrays support up to 2,048 elements per axis. Layered 2D sampling selects an integer layer while volume sampling can interpolate between slices. Mipmaps, nonzero border colors and integer texture conversions are outside the tested path. Set `RCD_SOFT_TEXTURE=0` in the OCI container environment or on the host for the on-demand launcher to disable software textures.
