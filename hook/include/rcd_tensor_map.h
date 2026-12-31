// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <stdint.h>
// Device-resident RCD map for 2-D tiles of 32-bit elements. Stride in
// elements. This ABI is distinct from an opaque NVIDIA CUtensorMap.
typedef struct {
  uint32_t magic, stride;
  uint64_t address;
  uint32_t width, height, box_x, box_y;
} rcd_tensor_map_2d;
static inline int rcd_tensor_map_init(rcd_tensor_map_2d *out, uint64_t address,
                                      uint32_t stride, uint32_t width,
                                      uint32_t height, uint32_t box_x,
                                      uint32_t box_y) {
  if (!out || !address || address % 4 || !width || !height || width > stride ||
      (uint64_t)height * stride > UINT32_MAX || !box_x || !box_y ||
      box_x > 256 || box_y > 256 || box_x % 4)
    return 0;
  rcd_tensor_map_2d value = {0x32444352, stride, address, width,
                             height,     box_x,  box_y};
  *out = value;
  return 1;
}
