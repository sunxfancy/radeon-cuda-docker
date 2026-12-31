// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda.h>
#include <random>
#include <string>
using U = uint32_t;
#define CHECK(call)                                                            \
  do {                                                                         \
    CUresult rc = (call);                                                      \
    if (rc) {                                                                  \
      fprintf(stderr, "%s: %d\n", #call, rc);                                  \
      return 1;                                                                \
    }                                                                          \
  } while (0)
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  std::string k = argv[1];
  CHECK(cuInit(0));
  CUdevice d;
  CHECK(cuDeviceGet(&d, 0));
  char name[256];
  CHECK(cuDeviceGetName(name, sizeof name, d));
  printf("%s %s\n", name, argv[1]);
  CUcontext ctx;
  CHECK(cuCtxCreate(&ctx, 0, d));
  CUmodule mod;
  CHECK(cuModuleLoad(&mod, argv[2]));
  CUfunction f;
  CHECK(cuModuleGetFunction(&f, mod, k.c_str()));
  std::array<U, 256> p;
  CUdeviceptr ptr;
  CHECK(cuMemAlloc(&ptr, sizeof p));
  std::mt19937 gen(9700);
  for (U n : {0u, 1u, 31u, 32u, 33u, 127u, 251u, 256u}) {
    for (auto &v : p)
      v = gen();
    if (k == "halfmin")
      for (auto &v : p)
        v &= 0xfbfffbffu; // finite halves
    if (k == "floating")
      for (auto &v : p)
        v = (v & 0x807fffff) | 0x40000000;
    if (k == "compare")
      p[32] = p[0]; // tie
    auto ref = p;
    if (k == "bounds") {
      for (U i = 0; i < n; i++)
        ref[i] = (p[i] ^ i) * 3 + 7;
    } else if (k == "compare") {
      for (int i = 0; i < 32; i++) {
        U a = p[i], b = p[i + 32];
        bool hi = int16_t(a >> 16) <= int16_t(b >> 16);
        bool lo = int16_t(a) <= int16_t(b);
        ref[i] = ((hi ? a : b) & 0xffff0000) | ((lo ? a : b) & 65535);
        ref[i + 32] = std::max(a, b);
        ref[i + 64] = hi;
        ref[i + 96] = lo;
        ref[i + 128] = a >= b;
      }
    } else if (k == "pointers") {
      for (U i = 0; i < std::min(n, 32u); i++)
        ref[i] = p[i + 32] + p[i + 64];
    } else if (k == "reduce_ops") {
      U lo = ~0u, hi = 0, bits = ~0u, any = 0, parity = 0;
      int32_t smin = INT32_MAX, smax = INT32_MIN;
      for (int i = 0; i < 32; i++) {
        U v = p[i];
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        bits &= v;
        any |= v;
        parity ^= v;
        smin = std::min(smin, int32_t(v));
        smax = std::max(smax, int32_t(v));
      }
      int pos = 32;
      for (U v : {lo, hi, bits, any, parity, U(smin), U(smax)}) {
        std::fill_n(ref.begin() + pos, 32, v);
        pos += 32;
      }
    } else if (k == "simd" || k == "relu") {
      for (U i = 0; i < 32; i++) {
        U a = p[i], b = p[i + 32], c = p[i + 64];
        auto pack = [&](auto fn) {
          auto part = [&](U s) {
            return U(fn((a >> s) & 65535, (b >> s) & 65535, (c >> s) & 65535)) &
                   65535;
          };
          return part(0) | (part(16) << 16);
        };
        if (k == "relu") {
          ref[i] = pack([](U x, U y, U z) {
            return std::max(0, int(std::min(int16_t(x + y), int16_t(z))));
          });
          ref[i + 32] = std::max({0, int32_t(a), int32_t(b), int32_t(c)});
          ref[i + 64] = pack([](U x, U y, U z) {
            return std::max(
                0, int(std::min({int16_t(x), int16_t(y), int16_t(z)})));
          });
          ref[i + 96] = std::max({0, int32_t(a + b), int32_t(c)});
          continue;
        }
        ref[i] = pack([](U x, U y, U) { return x + y; });
        ref[i + 32] = pack(
            [](U x, U y, U z) { return std::max(int16_t(x + y), int16_t(z)); });
        ref[i + 64] = pack([](U x, U y, U z) { return std::max({x, y, z}); });
        ref[i + 96] = pack([](U x, U y, U) { return std::min(x, y); });
        ref[i + 128] = std::min(a + b, c);
        ref[i + 160] = std::max({int32_t(a), int32_t(b), int32_t(c)});
      }
    } else if (k == "election") {
      std::fill_n(ref.begin(), 32, 0);
      ref[0] = 1;
    } else if (k == "masked") {
      std::fill(ref.begin() + 7, ref.begin() + 32, 99);
      ref[7] = 7;
    } else if (k == "floating") {
      for (int i = 0; i < 32; i++) {
        float x;
        std::memcpy(&x, &p[i], 4);
        for (U j = 0; j < n; j++)
          x = std::fma(x, 0.5f, 1.0f);
        std::memcpy(&ref[i], &x, 4);
      }
    } else if (k == "halfmin") {
      for (int i = 0; i < 32; i++) {
        ref[i] = ref[i + 32] = 0;
        for (int s : {0, 16}) {
          auto half = [&](int j) { return (p[j] >> s) & 65535; };
          auto less = [](U a, U b) {
            auto key = [](U h) { return h & 32768 ? 65535 - h : h + 32768; };
            return key(a) < key(b);
          };
          ref[i] |= std::max({half(i), half(i + 32), half(i + 64)}, less) << s;
          ref[i + 32] |= std::min(half(i + 32), half(i + 64), less) << s;
        }
      }
    } else if (k.find("transpose") == 0 || k.find("matrix") == 0) {
      int count = k.back() - '0';
      if (count != 1 && count != 2 && count != 4)
        return 2;
      int offset = count * 32;
      std::fill_n(ref.begin() + offset, offset, 0);
      for (int m = 0; m < count; m++)
        for (int i = 0; i < 64; i++) {
          int j = k[0] == 't' ? i % 8 * 8 + i / 8 : i;
          ref[offset + 32 * m + j / 2] |=
              ((p[32 * m + i / 2] >> (16 * (i % 2))) & 65535) << (16 * (j % 2));
        }
    } else if (k == "reduction") {
      U sum = 0;
      for (int i = 0; i < 32; i++)
        sum += p[i];
      std::fill_n(ref.begin() + 32, 32, sum);
      ref[64] += sum;
    } else
      return 2;
    CHECK(cuMemcpyHtoD(ptr, p.data(), sizeof p));
    CUdeviceptr a = ptr + 128, b = ptr + 256;
    void *args[] = {&ptr, &n, &a, &b};
    CHECK(cuLaunchKernel(f, k == "bounds" ? 8 : 1, 1, 1, 32, 1, 1, 0, nullptr,
                         args, nullptr));
    CHECK(cuCtxSynchronize());
    CHECK(cuMemcpyDtoH(p.data(), ptr, sizeof p));
    for (U i = 0; i < p.size(); i++)
      if (p[i] != ref[i]) {
        fprintf(stderr, "n=%u i=%u expected=%08x got=%08x\n", n, i, ref[i],
                p[i]);
        return 1;
      }
  }
  CHECK(cuMemFree(ptr));
  CHECK(cuModuleUnload(mod));
  CHECK(cuCtxDestroy(ctx));
  puts("PASS");
}
