// SPDX-License-Identifier: MPL-2.0
#include "modules.h"
int main() {
  Modules modules;
  auto cm = modules.cm;
  auto hm = modules.hm;

  unsigned n = 1 << 26;
  CUdeviceptr a, b;
  OK(cuMemAlloc(&a, n * 4));
  OK(cuMemAlloc(&b, 256));
  for (int k = 0; k < 3; k++) {
    auto name = k == 2 ? "reduce" : "tiny";
    CUfunction cf;
    void *hf;
    OK(cuModuleGetFunction(&cf, cm, name));
    OK(hipModuleGetFunction(&hf, hm, name));
    void *args[] = {&a, &b, &n};
    int blocks = k == 2 ? 64 : 1, threads = k == 2 ? 256 : 32,
        reps = k == 2 ? 20
               : k    ? 100
                      : 5000;
    for (int r = -1; r < 9; r++)
      for (int j = 0; j < 2; j++) {
        int cu = j ^ (r & 1);
        OK(cuMemsetD32(a, k == 2 ? 0x3f800000 : 0, k == 2 ? n : 32));
        OK(cuMemsetD32(b, 0, 64));
        OK(cuCtxSynchronize());
        auto sync = [&] {
          OK(cu ? int(cuCtxSynchronize()) : hipDeviceSynchronize());
        };
        auto start = chrono::steady_clock::now();
        for (int i = 0; i < reps; i++) {
          if (cu)
            OK(cuLaunchKernel(cf, blocks, 1, 1, threads, 1, 1, 0, nullptr, args,
                              nullptr));
          else
            OK(hipModuleLaunchKernel(hf, blocks, 1, 1, threads, 1, 1, 0,
                                     nullptr, args, nullptr));
          if (k == 1)
            sync();
        }
        sync();
        double us =
            chrono::duration<double, micro>(chrono::steady_clock::now() - start)
                .count() /
            reps;
        vector<float> out(k == 2 ? 64 : 32);
        OK(cuMemcpyDtoH(out.data(), k == 2 ? b : a, out.size() * 4));
        for (auto v : out)
          if (v != (k == 2 ? n / 64 : reps)) {
            cerr << "bad " << v << endl;
            return 1;
          }
        if (r >= 0)
          cout << name << k << " " << cu << " " << us << endl;
      }
  }
}
