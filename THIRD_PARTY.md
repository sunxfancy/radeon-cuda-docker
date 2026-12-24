# Third-party components

[中文](THIRD_PARTY.cn.md)

The [root license](LICENSE) applies to original project files. Preserve upstream notices and licenses when copying or distributing third-party material.

| Location | Origin | Terms and local changes |
| --- | --- | --- |
| `vendor/nbassembler/` | [NBAssembler b9a4e95](https://github.com/QianyanTech/NBAssembler/tree/b9a4e95f02c019d046dbd28a88effed74b57cc15/nbas) | [MIT](vendor/nbassembler/LICENSE). [Local ELF and kernel changes](vendor/nbassembler/README.md). |
| `lift/src/` except `main.rs` | [hetGPU 67bef29](https://github.com/Multi-V-VM/hetGPU/tree/67bef2966eed98a4e4cb9634f6310ed0b46d03ed/ptx/src/sass) | [MIT](lift/LICENSE-MIT) or [Apache-2.0](lift/LICENSE-APACHE). The test fixture in `ptx_recovery.rs` uses the pinned instruction constructors. |
| `examples/store_tid.cubin` and `.sass` | Built from [the example PTX](examples/store_tid.ptx) | Kernel fixture and disassembly. [Regeneration instructions](docs/reference.md#offline-sass-only-recovery). |

## External dependencies

The [runtime manifest](tools/packages/runtime.lock.json) identifies ZLUDA, ROCm packages and librocdxg. Setup also draws on system libraries, Docker images and optional NVIDIA tools. Downloaded libraries, headers, model weights and datasets remain subject to their own terms. Installing them locally does not establish permission to redistribute them. Check those terms before publishing any bundle or derived image.

The [CUDA API inventory](docs/reference.md#cuda-api-inventory) describes the generated metadata and pinned provider. Cargo dependencies are recorded in [Cargo.lock](lift/Cargo.lock).
