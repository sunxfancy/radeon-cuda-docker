# SPDX-License-Identifier: MPL-2.0
set -e
export ROCBLAS_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/rocblas/library
export LD_LIBRARY_PATH=/newdrv:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:$LD_LIBRARY_PATH
