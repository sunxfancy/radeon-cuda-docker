# 第三方组件

[English](THIRD_PARTY.md)

[根目录许可证](LICENSE)适用于项目原创文件。复制或分发第三方内容时，请保留上游的声明和许可证。

| 位置 | 来源 | 许可条款与本地修改 |
| --- | --- | --- |
| `vendor/nbassembler/` | [NBAssembler b9a4e95](https://github.com/QianyanTech/NBAssembler/tree/b9a4e95f02c019d046dbd28a88effed74b57cc15/nbas) | [MIT](vendor/nbassembler/LICENSE)。[本地对 ELF 和内核处理的修改](vendor/nbassembler/README.md)。 |
| `lift/src/`（`main.rs` 除外） | [hetGPU 67bef29](https://github.com/Multi-V-VM/hetGPU/tree/67bef2966eed98a4e4cb9634f6310ed0b46d03ed/ptx/src/sass) | [MIT](lift/LICENSE-MIT) 或 [Apache-2.0](lift/LICENSE-APACHE)。`ptx_recovery.rs` 中的测试夹具使用该锁定版本的指令构造函数。 |
| `examples/store_tid.cubin` 和 `.sass` | 由[示例 PTX](examples/store_tid.ptx) 构建 | 内核测试夹具及其反汇编。[重新生成的方法](docs/reference.cn.md#离线恢复仅含-sass-的程序)。 |

## 外部依赖

[运行时清单](tools/packages/runtime.lock.json)列出了 ZLUDA、ROCm 软件包和 librocdxg。安装过程还会用到系统库、Docker 镜像和可选的 NVIDIA 工具。下载的库、头文件、模型权重和数据集仍受各自条款约束。能够在本地安装，不代表获得了再分发的许可。发布任何打包文件或衍生镜像之前，请先核对这些条款。

[CUDA API 清单](docs/reference.cn.md#cuda-api-清单)说明了生成的元数据和锁定版本的 Provider。Cargo 依赖记录在 [Cargo.lock](lift/Cargo.lock) 中。
