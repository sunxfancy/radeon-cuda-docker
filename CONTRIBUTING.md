# Contributing

[中文](CONTRIBUTING.cn.md)

Start with a small reproducible case. A standalone CUDA program is particularly useful when a framework fails. For a new API, describe the ABI, error behavior, stream ordering and ownership of resources.

## Local checks

Run from the repository root with Python 3.11+ and stable Rust.

```shell
python -m unittest discover -v
python tools/check_repo.py
cargo test --locked --manifest-path lift/Cargo.toml
```

On x86-64 Linux with GCC, Bash and Python, use a virtual environment and run

```bash
python -m pip install --target .local/headers --only-binary=:all: --no-deps nvidia-cuda-runtime-cu12==12.8.90
bash tools/check-linux.sh
```

The Linux checks use stubbed MIOpen lifecycle and translator cache tests plus C syntax checks. The CI matrix also parses PowerShell scripts. No GPU, private credentials or self-hosted runner is needed.

For hardware changes, include the GPU, driver, provider revision, image digest, command, CPU reference and error tolerance. Report skipped tests explicitly. A performance change should include raw warm samples and the control configuration. The optional `./tests/integration/verify-stack.ps1 -IncludeBenchmarks` requires the full [fixture setup](docs/reference.md) and large downloads.

## Review checklist

- Add a regression test for the smallest failing input. Include unsupported inputs where a silent wrong result is possible.
- Regenerate API mappings using the [inventory process](docs/reference.md#cuda-api-inventory). Do not hand-edit the generated stream table.
- Keep source files in LF format. Keep downloads, weights, toolchains and logs out of Git.
- Submit only code you have the right to contribute. Do not attach proprietary binaries or private model weights.

## Licensing

Contributions to original project files are accepted under [MPL-2.0](LICENSE). Keep the SPDX identifier in new source files. For vendored code preserve upstream terms and document local changes. No separate CLA is required.

Publishing a fork does not require submitting a pull request. We welcome upstream patches. To import a downstream fix, verify its license, retain notices, credit its authors and link to the original revision. See [governance](GOVERNANCE.md).

## Choosing a regression check

Keep temporary captures and exploratory scripts under the ignored `.local/`
directory. Extend an existing suite when a fix needs a permanent reproducer.
Include a check that fails on the original bug and document external inputs.

Run `python -m unittest discover -v` from the repository root for the portable
tests in `tests/unit/`. The offline Python converters in `lift/tools/` provide
reference results. The deployed CUDA worker is Rust.

For GPU checks use `python lift/tools/differential.py --suite NAME` after
[preparing the tools](lift/README.md). Choose `lift` for translation accuracy,
`hook` for module loading and cache behavior, or `compare` for the offline
converter report. Select local resources with `--image`, `--volume`, `--distro`
and, for the first two suites, `--hook`.

## WSL regression suites

Use PowerShell 7 after preparing the [WSL runtime](docs/setup.md) and the
dependencies of the chosen framework. List cases before running tests.

```powershell
./tests/integration/test.ps1 -List
./tests/integration/test.ps1 -Suite math
./tests/integration/test.ps1 -Suite graph -Case half,bf16
./tests/integration/test.ps1 -Suite ssui -Case whisper -Dnn
./tests/integration/test.ps1 -Suite tensorflow -ImageNet -Case MobileNetV2
./tests/integration/test.ps1 -Suite qbench -CheckExisting
```

Use `-Case` to run a subset. Without it the runner checks every case in
the selected suite. The full Qwen suite compares Flash and math outputs
across both precisions. Individual Qwen cases only check completion.
`-CheckExisting` validates logs in `.local/` without running containers.
It does not establish that a new build passes. Check the failing log path
in the warning. The runner returns failure if any selected case fails.

Set `RCD_MODEL_ROOT` to override the SSUI model directory and
`RCD_BGE_SNAPSHOT` for a local BGE snapshot. `RCD_EXPECT_GPU` changes
the expected device substring for probes that default to R9700.
Selecting a different GPU does not establish support.

Keep actual model code in its framework fixture. Add ordinary cases to
`tests/integration/test.ps1` with positive execution checks. Keep distinct workflows
for TensorRT engine builds, OCI dispatch and cold-cache Rust validation.

## Where to put test code

Keep GPU launchers in [tests/integration](tests/integration/README.md). Place CUDA test sources in `tests/integration/cuda/`
and framework-specific test programs in `tests/integration/`. Shared timing
code lives in `tests/tools/rcd_measure.py`. Put host utilities in
`tools/` and package fetchers in `tools/packages/`. Prefer extending the
existing runner over adding another launcher.

Use `./tests/integration/setup/setup-assets.ps1 -Set vision`, `-Set mnist` or `-Set imagenet`
to prepare test inputs. Add `-Offline` to check cached inputs without
downloading them. ImageNet checks use the prepared TensorFlow Docker volumes.
