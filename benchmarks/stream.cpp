// SPDX-License-Identifier: MPL-2.0
#include "modules.h"
int main() {
  Modules modules;
  auto cm = modules.cm;
  auto hm = modules.hm;
  size_t n = 1 << 26, bytes = n * 4;
  CUdeviceptr a, b, c;
  for (auto p : {&a, &b, &c})
    OK(cuMemAlloc(p, bytes));
  vector<float> out(n);
  const char *names[] = {"copy_kernel",  "mul_kernel",     "add_kernel",
                         "triad_kernel", "nstream_kernel", "compute_kernel"};
  for (int k = 0; k < 6; k++) {
    if (k == 5) {
      n = 1 << 23;
      out.resize(n);
      bytes = n * 4;
    }
    float ref = k == 4 ? 161 : k + 1;
    if (k == 5) {
      ref = 1;
      for (int t = 0; t < 512; t++)
        ref = fmaf(ref, 0.999f, 2.f);
    }
    CUfunction cf;
    void *hf;
    OK(cuModuleGetFunction(&cf, cm, names[k]));
    OK(hipModuleGetFunction(&hf, hm, names[k]));
    void *args[] = {k == 1 ? &b : &a, k < 2 ? &c : &b, k < 2 ? (void *)&n : &c,
                    &n};
    vector<double> rates[2];
    for (int r = -2; r < 9; r++)
      for (int j = 0; j < 2; j++) {
        int cuda = j ^ (r & 1);
        OK(cuMemsetD32(a, 0x3f800000, n));
        OK(cuMemsetD32(b, k == 1 ? 0x40400000 : 0x40000000, n));
        OK(cuMemsetD32(c, 0x40a00000, n));
        OK(cuCtxSynchronize());
        auto start = chrono::steady_clock::now();
        for (int i = 0; i < 40; i++) {
          if (cuda)
            OK(cuLaunchKernel(cf, n / 256, 1, 1, 256, 1, 1, 0, nullptr, args,
                              nullptr));
          else
            OK(hipModuleLaunchKernel(hf, n / 256, 1, 1, 256, 1, 1, 0, nullptr,
                                     args, nullptr));
        }
        OK(cuda ? int(cuCtxSynchronize()) : hipDeviceSynchronize());
        double sec =
            chrono::duration<double>(chrono::steady_clock::now() - start)
                .count();
        if (r >= 0)
          rates[cuda].push_back((k == 5 ? n * 1024
                                        : bytes * (k < 2    ? 2
                                                   : k == 4 ? 4
                                                            : 3)) *
                                40e-9 / sec);
        OK(cuMemcpyDtoH(out.data(),
                        k == 1              ? b
                        : (k < 3 || k == 5) ? c
                                            : a,
                        bytes));
        for (float v : out)
          if (fabs(v - ref) > 0.001f || !isfinite(v)) {
            cerr << names[k] << " " << cuda << " wrong " << v << endl;
            return 2;
          }
      }
    cout << names[k] << endl;
    for (auto &v : rates) {
      for (double x : v)
        cout << x << " ";
      cout << endl;
    }
  }
}
