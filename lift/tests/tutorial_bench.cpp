// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>

#include <string>
#include <vector>

#define CU(x)                                                                  \
  do {                                                                         \
    auto s = (x);                                                              \
    if (s) {                                                                   \
      fprintf(stderr, "%s failed: %d\n", #x, int(s));                          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// CUDA 12.8 CUTLASS v3.8.0 wgmma_sm90.cu launch ABI. Maps are by value.
struct alignas(64) Map {
  CUtensorMap map;
  char extra[64];
};
static_assert(sizeof(Map) == 192);

int main(int argc, char **argv) {
  if (argc != 4 && argc != 5)
    return 2;
  const bool tn = std::string(argv[3]) == "TN";
  int m = 512, n = 256, k = argc == 5 ? std::atoi(argv[4]) : 1024;
  if (k <= 0 || k > 1024 || k % 64) return 2;
  int shape[] = {m, n, k};
  CU(cuInit(0));
  CUdevice dev;
  CU(cuDeviceGet(&dev, 0));
  char gpu[256];
  CU(cuDeviceGetName(gpu, sizeof gpu, dev));
  CUcontext ctx;
  CU(cuCtxCreate(&ctx, 0, dev));
  std::vector<_Float16> a(m * k), b(n * k), c(m * n);
  const bool fractional = std::getenv("RCD_FRACTIONAL") != nullptr;
  if (const char *seed = std::getenv("RCD_TEST_SEED"))
    std::srand(static_cast<unsigned>(std::strtoul(seed, nullptr, 10)));
  std::vector<int> left(m * k), right(n * k);
  std::vector<float> ref(m * n);
  auto init = [&](auto &input, auto &dense, int rows) {
    for (int i = 0; i < rows * k; i++) {
      int x = fractional ? rand() % 31 - 15 : (rand() % 2 ? 1 : -1);
      input[i] = _Float16(fractional ? x / 16.f : float(x));
      dense[tn ? i : (i % rows) * k + i / rows] = x;
    }
  };
  init(a, left, m);
  init(b, right, n);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      float v = 0;
      for (int t = 0; t < k; t += 16) {
        int dot = 0;
        for (int u = t; u < t + 16; u++)
          dot += left[i * k + u] * right[j * k + u];
        v = float(_Float16(v + (fractional ? dot / 256.f : float(dot))));
      }
      ref[i + j * m] = v;
    }
  CUdeviceptr A, B, C;
  CU(cuMemAlloc(&A, a.size() * 2));
  CU(cuMemAlloc(&B, b.size() * 2));
  CU(cuMemAlloc(&C, c.size() * 2));
  CU(cuMemcpyHtoD(A, a.data(), a.size() * 2));
  CU(cuMemcpyHtoD(B, b.data(), b.size() * 2));

  Map ma{}, mb{};
  auto encode = [&](Map &map, CUdeviceptr p, unsigned rows) {
    cuuint64_t dims[] = {tn ? unsigned(k) : rows, tn ? rows : unsigned(k)};
    cuuint64_t stride = dims[0] * 2;
    cuuint32_t box[] = {64, tn ? 128u : 8u}, step[] = {1, 1};
    CU(cuTensorMapEncodeTiled(
        &map.map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
        reinterpret_cast<void *>(p), dims, &stride, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  };
  encode(ma, A, m);
  encode(mb, B, n);
  CUdeviceptr trace = 0;
  std::vector<unsigned> stamps(8*4*16*4);
  if (std::getenv("RCD_TMA_CYCLES")) {
    CU(cuMemAlloc(&trace, stamps.size()*4));
    CU(cuMemsetD32(trace, 0, stamps.size()));
    const unsigned magic = 0x52434443;
    std::memcpy(reinterpret_cast<char*>(&ma.map)+32, &trace, 8);
    std::memcpy(reinterpret_cast<char*>(&ma.map)+40, &magic, 4);
  }
  unsigned char tile = 0;
  uint64_t atom = 1;
  _Float16 alpha = 1, beta = 0;
  void *args[] = {shape, &tile, &A, &ma, &B, &mb, &C, &m, &atom, &alpha, &beta};
  CUmodule mod;
  CUfunction f;
  auto start = std::chrono::steady_clock::now();
  CU(cuModuleLoad(&mod, argv[1]));
  {
    printf("module load %.2f ms\n",
           std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
               .count());
    start = std::chrono::steady_clock::now();
    CU(cuMemsetD16(C, 0x7e00, c.size()));
    std::string name = argv[2];
    CU(cuModuleGetFunction(&f, mod, name.c_str()));
    auto launch = [&] {
      CU(cuLaunchKernel(f, m / 128, n / 128, 1, 128, 1, 1, 0, nullptr, args,
                        nullptr));
    };
    launch();
    CU(cuCtxSynchronize());
    double first = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - start)
                       .count();
    CU(cuMemcpyDtoH(c.data(), C, c.size() * 2));
    float worst = 0;
    size_t bad = 0;
    for (size_t i = 0; i < c.size(); i++) {
      float err = std::abs(ref[i] - float(c[i]));
      worst = std::max(worst, err);
      if (err != 0) {
        if (bad++ < 3)
          fprintf(stderr, "%zu expected %g got %g\n", i, ref[i], double(c[i]));
      }
    }
    printf("%s %s setup+first=%.2f ms compared=%zu errors=%zu max_abs=%g\n",
           gpu, argv[3], first, c.size(), bad, worst);
    if (bad)
      return 1;
    if (trace) {
      if (k != 1024) return 2;
      std::vector<unsigned> samples[4];
      for (int run=0; run<7; ++run) {
        launch();
        CU(cuMemcpyDtoH(stamps.data(), trace, stamps.size()*4));
        for (unsigned wave=0; wave<32; ++wave)
          for (unsigned stage=1; stage<15; ++stage) {
            auto t=&stamps[(wave*16+stage)*4];
            for (unsigned j=0; j<4; ++j) {
              unsigned delta=j==3 ? t[3]-t[0] : t[j+1]-t[j];
              if (!delta || delta>100000000) return 3;
              samples[j].push_back(delta);
            }
          }
      }
      printf("%s shader cycles n=%zu", argv[3], samples[0].size());
      const char *labels[]={"wait","compute","publish","total"};
      for(int j=0;j<4;++j) {
        auto &v=samples[j];
        std::sort(v.begin(),v.end());
        printf(" %s=%u",labels[j],v[v.size()/2]);
      }
      puts("");
    }
    if (trace || std::getenv("RCD_CHECK_ONLY")) {
      CU(cuCtxDestroy(ctx));
      return 0;
    }
    CUevent begin, end;
    CU(cuEventCreate(&begin, 0));
    CU(cuEventCreate(&end, 0));
    for (int i = 0; i < 3; i++)
      launch();
    std::vector<double> times;
    for (int sample = 0; sample < 11; sample++) {
      CU(cuEventRecord(begin, nullptr));
      for (int i = 0; i < 10; i++)
        launch();
      CU(cuEventRecord(end, nullptr));
      CU(cuEventSynchronize(end));
      float ms;
      CU(cuEventElapsedTime(&ms, begin, end));
      times.push_back(ms * 100);
    }
    std::sort(times.begin(), times.end());
    printf("512x256x%d median=%.3f us p10=%.3f p90=%.3f TFLOP/s=%.3f\n", k,
           times[5], times[1], times[9], 2. * m * n * k / times[5] / 1e6);
    CU(cuEventDestroy(begin));
    CU(cuEventDestroy(end));
  }
  CU(cuCtxDestroy(ctx));
}
