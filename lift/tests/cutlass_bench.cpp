// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <dlfcn.h>
#include <random>
#include <vector>

#define CU(x)                                                                  \
  do {                                                                         \
    auto s = (x);                                                              \
    if (s) {                                                                   \
      fprintf(stderr, "%s failed: %d\n", #x, int(s));                          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
struct Params {
  CUdeviceptr a, b, c;
};
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  const int depth = std::atoi(argv[3]);
  if (depth != 16 && depth != 64)
    return 2;
  constexpr int count = 4096;
  CU(cuInit(0));
  CUdevice dev;
  CU(cuDeviceGet(&dev, 0));
  char gpu[256];
  CU(cuDeviceGetName(gpu, sizeof gpu, dev));
  if (std::strstr(argv[2], "__rcd_gfx12_chain_v1") &&
      (!std::strstr(gpu, "R9700") ||
       !dlsym(RTLD_DEFAULT, "rcd_gfx12_chain_v1")))
    return 2;
  CUcontext ctx;
  CU(cuCtxCreate(&ctx, 0, dev));
  Params p;
  std::mt19937 rng(9700);
  std::vector<uint16_t> a(count * 64 * depth), b(count * 16 * depth);
  std::vector<float> c(count * 1024), ref(c.size());
  std::vector<float> A(a.size()), B(b.size());
  auto fill = [&](auto &packed, auto &dense, int rows) {
    for (int m = 0; m < count; m++)
      for (int r = 0; r < rows; r++)
        for (int t = 0; t < depth; t++) {
          auto u = rng();
          uint16_t h = (u & 0x83ff) | ((12 + (u >> 16) % 5) << 10);
          packed[m * rows * depth + (t / 8) * rows * 8 + r * 8 + t % 8] = h;
          dense[(m * rows + r) * depth + t] =
              std::ldexp(float(1024 + (h & 1023)), ((h >> 10) & 31) - 25) *
              (h & 32768 ? -1 : 1);
        }
  };
  fill(a, A, 64);
  fill(b, B, 16);
  for (int m = 0; m < count; m++)
    for (int r = 0; r < 64; r++)
      for (int j = 0; j < 16; j++) {
        double v = 0;
        for (int t = 0; t < depth; t++)
          v +=
              double(A[(m * 64 + r) * depth + t]) * B[(m * 16 + j) * depth + t];
        ref[m * 1024 + r * 16 + j] = float(v);
      }
  CU(cuMemAlloc(&p.a, a.size() * 2));
  CU(cuMemAlloc(&p.b, b.size() * 2));
  CU(cuMemAlloc(&p.c, c.size() * 4));
  CU(cuMemcpyHtoD(p.a, a.data(), a.size() * 2));
  CU(cuMemcpyHtoD(p.b, b.data(), b.size() * 2));
  CU(cuMemsetD32(p.c, 0x7fc00000, c.size()));
  CUmodule mod;
  CUfunction f;
  void *args[] = {&p};
  auto start = std::chrono::steady_clock::now();
  CU(cuModuleLoad(&mod, argv[1]));
  CU(cuModuleGetFunction(&f, mod, argv[2]));
  auto launch = [&] {
    CU(cuLaunchKernel(f, count, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
  };
  launch();
  CU(cuCtxSynchronize());
  double first = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - start)
                     .count();
  CU(cuMemcpyDtoH(c.data(), p.c, c.size() * 4));
  float worst = 0;
  size_t bad = 0;
  for (size_t i = 0; i < c.size(); i++) {
    float err = std::abs(ref[i] - c[i]);
    worst = std::max(worst, err);
    if (!std::isfinite(c[i]) || err > 2e-5f + 2e-5f * std::abs(ref[i])) {
      if (bad++ < 3)
        fprintf(stderr, "%zu expected %g got %g\n", i, ref[i], c[i]);
    }
  }
  printf("%s %s load+first=%.2f ms compared=%zu errors=%zu max_abs=%g\n", gpu,
         argv[1], first, c.size(), bad, worst);
  if (bad)
    return 1;
  CUevent begin, end;
  CU(cuEventCreate(&begin, 0));
  CU(cuEventCreate(&end, 0));
  for (int i = 0; i < 20; i++)
    launch();
  std::vector<double> times;
  for (int sample = 0; sample < 21; sample++) {
    CU(cuEventRecord(begin, nullptr));
    for (int i = 0; i < 100; i++)
      launch();
    CU(cuEventRecord(end, nullptr));
    CU(cuEventSynchronize(end));
    float ms;
    CU(cuEventElapsedTime(&ms, begin, end));
    times.push_back(ms * 10);
  }
  std::sort(times.begin(), times.end());
  printf("4096x64x16x%d median=%.3f us p10=%.3f p90=%.3f TFLOP/s=%.3f\n", depth,
         times[10], times[2], times[18],
         count * 2048. * depth / times[10] / 1e6);
  CU(cuCtxDestroy(ctx));
}
