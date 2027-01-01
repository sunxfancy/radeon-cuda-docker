# 科研 CUDA 冒烟测试

在 PowerShell 运行 `./tests/integration/science/run.ps1`。需要 Docker Desktop、WSL GPU 访问权限和现有的 `rcd-wsl-721-zluda-caa2cea` 卷。脚本将固定版本的源码下载至 .local，在 nvidia/cuda:12.8.1-devel-ubuntu24.04 中离线编译。每个程序限时 120 秒，失败时脚本返回非零退出码。

R9700 通过 ZLUDA 执行 compute_80 PTX，18 项全部通过。测试仅覆盖源码编译路径，未测性能或仅含 SASS 的二进制程序。

- [PolyBench/GPU](https://github.com/sgrauerg/polybenchGpu/tree/5584aaa7d0be810ff5eb0b61c49fb64ecc81ba4c) 的 14 项 CPU 对照全部通过，覆盖线性代数、卷积、Jacobi 和 FDTD。脚本在临时副本中将维度设为 256、迭代宏设为 10，检查 CUDA 调用并拒绝非有限值。上游容差从 0.05% 到 10.05%（FDTD），接近零的数值有豁免。
- [CUDA Samples v12.8](https://github.com/NVIDIA/cuda-samples/tree/v12.8/Samples/5_Domain_Specific) 通过了 BlackScholes（最大绝对误差 1.14e-5）、binomialOptions（CPU/GPU L1 为 7.93e-7）、fastWalshTransform（L2 为 1.02e-7）和 quasirandomGenerator（两组 L1 均低于 1e-6）。

## 完整应用测试

在仓库根目录运行 `./tests/integration/science/apps.ps1`。需要额外的 `rcd-math-721` 和 `rcd-blas-721` 卷。脚本下载并校验源码和 Python 3.12 wheel，在 Triton 24.12 容器（CUDA 12.6）内离线构建并测试。已有的 .local/apps/lmp 会复用。需要 WSL 中的 Cargo 和 Rust 工具链，以及 nvidia/cuda:12.8.1-devel-ubuntu24.04 镜像提供的驱动头文件。首次构建可能需要联网下载 Rust 依赖。

- OpenMM 8.6.1 默认报告 8.5 时触发 NVRTC 架构错误。设置 `ZLUDA_CC=8.0` 后，64 粒子谐振链运行 100 步 Verlet 积分，CUDA 与 Reference 最大坐标差为 7.03e-6 nm，势能差为 6.66e-5 kJ/mol。
- LAMMPS 22 Jul 2025 以 compute_80 编译 CUDA GPU 包。864 个原子运行 20 步 NVE，CPU 构造邻居表，GPU 计算全部粒子对作用力。5 个输出点的每原子总能量与 CPU 最大相差 4e-7 LJ 单位。
- ASTRA Toolbox 2.6.0 在 R9700 上通过二维平行束测试。64×64 圆盘、180 个角度的投影与 CPU 相对 L2 差为 1.22e-6，滤波反投影与 CPU 相对 L2 差为 0.0215。相对原图的重建误差分别为 GPU 0.0913、CPU 0.0830。另一个 32×32 方块算例运行 5 步 SIRT_CUDA 后均方误差为 0.0303。
### 三维 CT 与纹理

[平行束](ct3d.py)和[全圆锥束](cone.py)均使用含球体和偏心方块的合成体模。下表列出重建体与原始体模的相对 L2 误差。各规模的角度数和探测器大小也随之变化，两种几何的结果不能直接用于比较算法优劣。512³ 测试仅投影数组就占 2.25 GiB，另需体数据、临时缓冲和主机内存。

| 重建算法 | 体素网格 | 投影角度数 | 探测器行×列 | 相对 L2 误差 |
| --- | --- | ---: | --- | ---: |
| SIRT3D_CUDA | 32³ | 48 | 32×48 | 0.20614 |
| SIRT3D_CUDA | 128³ | 192 | 128×192 | 0.19074 |
| SIRT3D_CUDA | 256³ | 384 | 256×384 | 0.18778 |
| FDK_CUDA | 64³ | 128 | 96×96 | 0.12529 |
| FDK_CUDA | 128³ | 256 | 192×192 | 0.09340 |
| FDK_CUDA | 256³ | 512 | 384×384 | 0.06721 |
| FDK_CUDA | 512³ | 1,024 | 768×768 | 0.04981 |

平行束检测零度投影的逐行求和以及投影总量（容差 2%），20 步 SIRT 的误差上限为 0.35。锥束检查投影尺寸、数值范围与 FDK 重建误差（上限 0.30）。

ASTRA 2.6.0 的这些内核使用二维和分层二维纹理。[独立的 tex3D 测试](tex3d.cu)对 7×5×3 数组做点采样和八邻点三线性插值，覆盖归一化与非归一化坐标、钳位、零边界、重复、镜像和混合寻址。FP32 单、双、四通道各 6,144 个样本，与 CPU 对照的最大绝对误差分别为 9.54e-7、3.82e-6、3.82e-6（容差 2e-5）。

### 默认运行时

脚本从同一份源码构建 OCI 启动器、驱动、软件纹理库和 PTX 转换工具。它在一次性容器中运行启动器，由空操作代替嵌套的 runc，使用生成的默认进程环境执行 ASTRA。Docker 提供设备、数学库和挂载。未修改宿主机 Docker 注册，也未验证完整安装包。ASTRA 使用默认报告的 8.5，无需 OpenMM 的架构覆盖。

软件纹理支持每轴最多 2,048 个元素的 FP32 三维数组。分层二维纹理按整数选择层，三维纹理可在层间插值。未覆盖 mipmap、非零边界颜色或整数纹理转换。OCI 用户可在容器环境中设置 `RCD_SOFT_TEXTURE=0` 关闭，按需启动器用户在宿主机设置同名变量。
