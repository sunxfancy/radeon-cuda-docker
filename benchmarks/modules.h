// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cuda.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>
using namespace std;
extern "C" {
int hiprtcCreateProgram(void **, const char *, const char *, int, void *,
                        void *);
int hiprtcCompileProgram(void *, int, const char **);
int hiprtcGetCodeSize(void *, size_t *);
int hiprtcGetCode(void *, char *);
int hipModuleLoadData(void **, const void *);
int hipModuleGetFunction(void **, void *, const char *);
int hipModuleLaunchKernel(void *, unsigned, unsigned, unsigned, unsigned,
                          unsigned, unsigned, unsigned, void *, void **,
                          void **);
int hipDeviceSynchronize();
}
#define OK(x)                                                                  \
  do {                                                                         \
    int err = (x);                                                             \
    if (err) {                                                                 \
      cerr << #x << " error " << err << endl;                                  \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// The runtime volume ships the HIP libraries without SDK headers.
// Load the same source as HIPRTC machine code and NVCC PTX in one context.
struct Modules {
  CUmodule cm;
  void *hm;
  Modules() {
    OK(cuInit(0));
    CUcontext ctx;
    OK(cuDevicePrimaryCtxRetain(&ctx, 0));
    OK(cuCtxSetCurrent(ctx));
    char name[256];
    OK(cuDeviceGetName(name, 256, 0));
    cout << name << endl;
    ifstream file("k.cu");
    string src((istreambuf_iterator<char>(file)), {});
    void *prog;
    OK(hiprtcCreateProgram(&prog, src.c_str(), "stream.hip", 0, nullptr,
                           nullptr));
    const char *flags[] = {"--gpu-architecture=gfx1201", "-O3"};
    OK(hiprtcCompileProgram(prog, 2, flags));
    size_t len;
    OK(hiprtcGetCodeSize(prog, &len));
    vector<char> code(len);
    OK(hiprtcGetCode(prog, code.data()));
    OK(hipModuleLoadData(&hm, code.data()));

    OK(cuModuleLoad(&cm, "k.ptx"));
  }
};
