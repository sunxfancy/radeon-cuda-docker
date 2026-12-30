// SPDX-License-Identifier: MPL-2.0
#include "rcd_tensor_map.h"
#include <cuda.h>
#include <string.h>

// The opaque object is consumed by lifted UTMA instructions on this runtime.
CUresult CUDAAPI cuTensorMapEncodeTiled(
    CUtensorMap *map, CUtensorMapDataType type, cuuint32_t rank, void *address,
    const cuuint64_t *dims, const cuuint64_t *pitch, const cuuint32_t *box,
    const cuuint32_t *steps, CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promotion,
    CUtensorMapFloatOOBfill fill) {
  if (!map || !address || !dims || !pitch || !box || !steps ||
      (uintptr_t)address % 16 || (uintptr_t)map % 64)
    return CUDA_ERROR_INVALID_VALUE;
  // Packed half maps for CTA-local SW128 TMA transfers.
  // Use a separate tag so generic 32-bit UTMA cannot consume them.
  if (rank == 2 && type == CU_TENSOR_MAP_DATA_TYPE_FLOAT16 &&
      interleave == CU_TENSOR_MAP_INTERLEAVE_NONE &&
      swizzle == CU_TENSOR_MAP_SWIZZLE_128B &&
      (promotion == CU_TENSOR_MAP_L2_PROMOTION_NONE ||
       promotion == CU_TENSOR_MAP_L2_PROMOTION_L2_128B) &&
      fill == CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE &&
      steps[0] == 1 && steps[1] == 1 && box[0] == 64 &&
      box[1] && box[1] <= 256 && box[1] % 8 == 0) {
    if (!dims[0] || !dims[1] || dims[0] > UINT32_MAX ||
        dims[1] > UINT32_MAX / dims[0] || dims[0] % 64 ||
        dims[1] % 64 || pitch[0] != dims[0] * 2)
      return CUDA_ERROR_INVALID_VALUE;
    rcd_tensor_map_2d half = {0x36444352, (uint32_t)dims[0], (uintptr_t)address,
                              (uint32_t)dims[0], (uint32_t)dims[1], box[0], box[1]};
    memset(map, 0, sizeof(*map));
    memcpy(map, &half, sizeof half);
    return CUDA_SUCCESS;
  }
  if (rank != 2 ||
      (type != CU_TENSOR_MAP_DATA_TYPE_UINT32 &&
       type != CU_TENSOR_MAP_DATA_TYPE_INT32 &&
       type != CU_TENSOR_MAP_DATA_TYPE_FLOAT32) ||
      interleave != CU_TENSOR_MAP_INTERLEAVE_NONE ||
      swizzle != CU_TENSOR_MAP_SWIZZLE_NONE ||
      promotion != CU_TENSOR_MAP_L2_PROMOTION_NONE ||
      fill != CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE || steps[0] != 1 ||
      steps[1] != 1)
    return CUDA_ERROR_NOT_SUPPORTED;
  rcd_tensor_map_2d descriptor;
  if (dims[0] > UINT32_MAX || dims[1] > UINT32_MAX || pitch[0] % 16 ||
      pitch[0] / 4 > UINT32_MAX ||
      !rcd_tensor_map_init(&descriptor, (uintptr_t)address, pitch[0] / 4,
                           dims[0], dims[1], box[0], box[1]))
    return CUDA_ERROR_INVALID_VALUE;
  memset(map, 0, sizeof(*map));
  memcpy(map, &descriptor, sizeof descriptor);
  return CUDA_SUCCESS;
}
