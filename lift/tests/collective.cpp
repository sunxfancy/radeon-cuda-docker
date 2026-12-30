// SPDX-License-Identifier: MPL-2.0
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <dlfcn.h>
#include <random>
#include <string>
#define CHECK(call)                                                            \
  do {                                                                         \
    CUresult rc = (call);                                                      \
    if (rc) {                                                                  \
      fprintf(stderr, "%s: %d\n", #call, rc);                                  \
      return 1;                                                                \
    }                                                                          \
  } while (0)
using U = uint32_t;
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::string k = argv[1];
  CHECK(cuInit(0));
  CUdevice dev;
  CHECK(cuDeviceGet(&dev, 0));
  char name[256];
  CHECK(cuDeviceGetName(name, sizeof name, dev));
  printf("%s %s\n", name, argv[1]);
  CUcontext ctx;
  CHECK(cuCtxCreate(&ctx, 0, dev));
  CUmodule m;
  CHECK(cuModuleLoad(&m, "collective.cubin"));
  CUfunction f;
  std::string entry = k;
  if (std::getenv("RCD_TEST_CHAIN") && (k == "accumulate" || k == "pairbf")) {
    if (!std::strstr(name, "R9700") ||
        !dlsym(RTLD_DEFAULT, "rcd_gfx12_chain_v1"))
      return 2;
    entry += "__rcd_gfx12_chain_v1";
  }
  CHECK(cuModuleGetFunction(&f, m, entry.c_str()));
  CUdeviceptr ptr, map;
  std::array<U, 1728> p;
  CHECK(cuMemAlloc(&ptr, sizeof p));
  CHECK(cuMemAlloc(&map, sizeof(CUtensorMap)));
  std::mt19937 gen(900);
  for (int trial = 0; trial < 8; trial++) {
    for (auto &v : p)
      v = gen();
    auto ref = p;
    unsigned threads = 32;
    if (k == "bulk_reduce") {
      for (int i = 0; i < 32; i++)
        ref[i + 32] += p[i];
    } else if (k == "bulk" || k == "inbound") {
      for (int i = 0; i < 32; i++)
        ref[i + 32] = p[i] ^ (k == "bulk" ? 123 : 0);
    } else if (k == "tensor" || k == "tensor_in") {
      alignas(64) CUtensorMap desc;
      int width = trial % 2 ? 8 : 12, height = trial % 3 ? 6 : 4;
      cuuint64_t dims[] = {cuuint64_t(width), cuuint64_t(height)},
                 pitch[] = {64};
      cuuint32_t box[] = {8, 4}, steps[] = {1, 1};
      CHECK(cuTensorMapEncodeTiled(
          &desc, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2,
          reinterpret_cast<void *>(ptr + 512), dims, pitch, box, steps,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      CHECK(cuMemcpyHtoD(map, &desc, sizeof desc));
      for (int i = 0; i < 32; i++) {
        int x = 2 + i % 8, y = 1 + i / 8, j = 128 + y * 16 + x;
        bool valid = x < width && y < height;
        if (k == "tensor_in")
          ref[i + 32] = valid ? p[j] : 0;
        else if (valid)
          ref[j] = p[i] ^ 123;
      }
    } else if (k == "cluster") {
      threads = 32;
      for (int i = 0; i < 128; i++)
        ref[i + 128] = p[i ^ 32];
    } else if (k == "pairbf" || k == "pairs8" || k == "accumulate" ||
               k == "gemm" || k == "bf16" || k == "int8mm" || k == "fp8mm" ||
               k == "binarymm") {
      threads = 128;
      const bool binary = k == "binarymm",
                 integer = k == "int8mm" || k == "pairs8";
      const int bits = binary ? 1 : (integer || k == "fp8mm") ? 8 : 16;
      const int depth = 256 / bits;
      int data[80][256];
      int cols = k == "pairbf" || k == "pairs8" || k == "accumulate" ? 16 : 8;
      static const U fp16[] = {0xc000, 0xbc00, 0, 0x3c00, 0x4000};
      static const U bf16[] = {0xc000, 0xbf80, 0, 0x3f80, 0x4000};
      static const U fp8[] = {0xc0, 0xb8, 0, 0x38, 0x40};
      std::fill_n(p.begin(), 512 + 8 * cols, 0);
      for (int row = 0; row < 64 + cols; row++)
        for (int t = 0; t < depth; t++) {
          int x = gen() % 5;
          int value = binary    ? int(gen() % 2)
                      : integer ? int(gen() % 256) - 128
                                : x - 2;
          data[row][t] = value;
          U code = binary                           ? U(value)
                   : integer                        ? U(value) & 255
                   : k == "fp8mm"                   ? fp8[x]
                   : (k == "bf16" || k == "pairbf") ? bf16[x]
                                                    : fp16[x];
          int offset = (row / 8) * 2048 + (t * bits / 128) * 1024 +
                       (row % 8) * 128 + t * bits % 128;
          p[offset / 32] |= code << (offset % 32);
        }
      ref = p;
      for (int r = 0; r < 64; r++)
        for (int c = 0; c < cols; c++) {
          int sum = 0;
          for (int t = 0; t < depth; t++)
            sum += data[r][t] * data[64 + c][t];
          int lane = (r / 16) * 32 + (r % 8) * 4 + (c % 8) / 2;
          int slot = (r % 16 / 8) * 2 + c % 2;
          U &out = ref[cols == 16 ? 640 + (4 * (c / 8) + slot) * 128 + lane
                                  : 576 + 4 * lane + slot];
          if (binary || integer)
            out = cols == 16 ? 2 * sum : sum;
          else {
            float value = cols == 16 ? 2 * sum : sum;
            std::memcpy(&out, &value, 4);
          }
        }
    } else
      return 2;
    CHECK(cuMemcpyHtoD(ptr, p.data(), sizeof p));
    void *args[] = {&ptr, &map};
    CHECK(cuLaunchKernel(f, k == "cluster" ? 4 : 1, 1, 1, threads, 1, 1, 0,
                         nullptr, args, nullptr));
    CHECK(cuCtxSynchronize());
    CHECK(cuMemcpyDtoH(p.data(), ptr, sizeof p));
    for (int i = 0; i < int(p.size()); i++)
      if (p[i] != ref[i]) {
        fprintf(stderr, "trial %d i=%d expected=%08x got=%08x\n", trial, i,
                ref[i], p[i]);
        return 1;
      }
  }
  CHECK(cuMemFree(ptr));
  CHECK(cuMemFree(map));
  CHECK(cuModuleUnload(m));
  CHECK(cuCtxDestroy(ctx));
  puts("PASS");
}
