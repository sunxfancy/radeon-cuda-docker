# Failed experiments and design decisions

[中文](lessons.cn.md) · [Architecture](architecture.md) · [Experiment log](reference.md) · [Attention](native-sdpa.md) · [Measurements](benchmarks.md)

The most misleading result in this project was a passing Whisper sample. Its token IDs matched the CPU, yet a GPU kernel in timestamp processing failed to translate. A model can produce a plausible answer without exercising every path we intended to validate.

These cases come from historical R9700 experiments under WSL2. Each entry separates the observation from the design decision and proposes a test that could change it. The results describe particular builds and fixtures. They are not current failure claims about upstream projects.

## 1. A library search path did not fix every image

**Why try it**　Putting the compatibility libraries first preserves the original entrypoint and keeps application arguments intact.

**What happened**　The NGC vectorAdd sample failed both without injection and with its default Ubuntu 22.04 loader. Running the same ELF with the newer Noble loader passed two checks of 50,000 elements. The sample contained sm_90 PTX. This comparison did not isolate a specific missing glibc symbol.

**Decision**　Separate loader problems from translation problems. Keep ordinary argv in base mode. Limit explicit loader invocation to known launch contracts, such as the direct Conda Python profiles. A loader command cannot transparently replace an arbitrary shell entrypoint.

**Retest**　Hold the image digest, executable, libraries and arguments fixed. Compare loader diagnostics and output under each loader before widening the default.

## 2. One recovered kernel was a poor translator benchmark

**Why try it**　An existing SASS lifter could save substantial work if it recovered real device code without the source PTX.

**What happened**　Bypassing recovery for store_tid.cubin reached cuModuleGetFunction and returned error 500. Recovery passed. In a separate seven-fixture SM80 comparison the historical hetGPU adapter emitted usable PTX for thread ID only. It emitted no PTX for integer addition, FP32 FMA, a predicate, a loop, shared-memory exchange or integer matrix multiplication. The adapted NBAssembler path passed all seven against CPU formulas and source PTX.

**Decision**　Prefer embedded PTX with the required entries. Restrict recovery to supported SM80 patterns. The current worker uses Rust. The seven results belong to the historical comparison, not an assurance about arbitrary Rust translations. ptxas checks assembly, not numerical equivalence.

**Retest**　Keep source PTX out of the translator input. Compare every output and separately record missing PTX, assembly failure, launch failure and wrong values. Add divergent control flow and synchronization cases before broadening coverage.

## 3. Registration interception missed static CUDA runtimes

**Why try it**　The registration callbacks connect host stubs to device symbols before launch.

**What happened**　The CUDA 12.8 static demo linked libcudart_static.a and bypassed the registration preload. It still used the dynamic Driver API. With that interception active, the static demo passed with an empty cache and no registration preload.

**Decision**　Keep the driver and runtime entry points. For translated library loads the original Fatbin lifetime does not extend to temporary PTX, so the shim removes CU_LIBRARY_BINARY_IS_PRESERVED for the replacement and retains other options.

**Retest**　Build both linkage variants without embedded PTX. Inspect dependencies and exercise both default and nonblocking streams from a cold cache. Record which callback or driver lookup actually fired.

## 4. A model-specific operator patch did not generalize

**Why try it**　VisionOps could isolate whether missing convolution, pooling or normalization support blocked a few vision models.

**What happened**　The opt-in TorchFunctionMode routed selected FP32 NCHW inference operations through custom NVRTC kernels and synchronized after each launch. These tests provided no coverage for training, other layouts or a client calling cuDNN directly.

**Decision**　Keep targeted patches as diagnostic experiments. Put reusable descriptor handling and graph execution at the cuDNN boundary. A model running through a patch cannot establish support for the original library calls.

**Retest**　Run the same workload without Python dispatch changes, check outputs and gradients, then exercise the same library operation from another frontend.

## 5. A fused prompt did not imply fused decoding

**Why try it**　A cuDNN backend can serve different framework builds without linking a separate router to each libtorch ABI.

**What happened**　In the PyTorch 2.6 cuDNN-only test, prompt processing used 24 fused calls. The next seven cached single-token steps used math because the frontend rejected that cuDNN query shape. Disabling the cache yielded 192 fused calls over eight steps by recomputing each prefix. It changed the workload.

**Decision**　The torch26 C++ router remains a version-specific control. The tested PyTorch 2.9.1 CUDA 13.0 / cuDNN 9.13 build preferred cuDNN under experimental SM90 reporting. The CUDA 12.8 / cuDNN 9.8 build still preferred built-in Flash. Reporting SM90 affects the entire process and cannot be a universal default.

**Retest**　Keep KV caching on. Count prefill, one-token decode and backward separately. Compare token IDs, outputs and gradients. If no graph reaches the engine, inspect frontend selection before editing the matcher.

## 6. Matching Whisper tokens concealed a translation failure

**Why try it**　Exact token equality is a useful end-to-end check for deterministic decoding.

**What happened**　In the extra Whisper speech check the sample matched the CPU. stderr also reported a CUB DeviceSelectSweepKernel translation failure during timestamp processing. The historical record does not establish how that failure was handled.

**Decision**　Report token equality and timestamp coverage separately. Do not infer a successful fallback or correct timestamp selection from matching text.

**Retest**　Force a timestamp-producing case, compare segment boundaries to a reference and capture kernel diagnostics. Keep timestamp selection unverified until both checks pass.

## 7. Two TensorRT engines did not validate the original single engine

**Why try it**　One engine would let TensorRT select tactics and fuse the complete ResNet18 graph.

**What happened**　The single-engine classifier failed during Myelin autotuning. The tested workaround split the ONNX graph after global average pooling, exposed intermediate convolution outputs to avoid unsupported residual fusion, and passed the intermediate buffer on the same GPU stream. It also used an experimental driver and tactic restrictions.

**Decision**　Label the result as two-engine inference. The changes establish a workable combination but do not isolate a single root cause or validate unrestricted engine construction.

**Retest**　Keep the original unsplit graph as a regression case. Restore one optimization at a time. Record build failures separately from runtime output errors.

## 8. Discarding a MIOpen handle after each call was costly

**Why try it**　Short-lived handles simplify ownership and avoid accidentally sharing stream state.

**What happened**　On the recorded FP32 ResNet18 test, with asynchronous launches and verbose logging off in both cases, median latency went from 127.84 ms without reuse to 2.78 ms with reuse. The test used five warmups and twenty synchronized forwards including output readback.

**Decision**　Keep one idle handle per live cuDNN context, lend it exclusively, rebind the stream on checkout and discard it on failure or teardown. Do not extrapolate this timing to other models or compare across operating systems as if only the hook changed.

**Retest**　Repeat with identical synchronization and logging. Test overlapping calls, stream changes, context isolation and failed rebinding in addition to latency.

## Evidence and future reports

| Cases | Where to check |
| --- | --- |
| 1–4, 6 | [Historical probes](reference.md). Search for vectorAdd, NBAssembler, libcudart_static.a, VisionOps and DeviceSelectSweepKernel. |
| 5 | [SDPA selection and launch counts](native-sdpa.md) |
| 7–8 | [Benchmark conditions and limitations](benchmarks.md) and [TensorRT and MIOpen details](reference.md) |

When adding a case, record the image digest, GPU, library versions, profile and cache state. Include the smallest failing command, a control differing in one variable where feasible, the first failing API or log line, and the expected output. Label hypotheses explicitly. When fixed, keep the original failure and link the passing regression test.
