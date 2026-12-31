// SPDX-License-Identifier: MPL-2.0
// Load the cuDNN 9 ABI at runtime. The test image only needs CUDA headers.
#include <cstdio>
#include <cuda.h>
#include <dlfcn.h>
#include <unistd.h>

#define CHECK(expr)                                                            \
  do {                                                                         \
    int code = (expr);                                                         \
    if (code) {                                                                \
      fprintf(stderr, "%s returned %d\n", #expr, code);                        \
      return 1;                                                                \
    }                                                                          \
  } while (0)
#define LOAD(symbol, ...)                                                      \
  auto symbol = reinterpret_cast<int (*)(__VA_ARGS__)>(dlsym(lib, #symbol));   \
  if (!symbol) {                                                               \
    fprintf(stderr, "%s\n", dlerror());                                        \
    return 2;                                                                  \
  }

int main() {
  CHECK(cuInit(0));
  CUcontext ctx;
  CHECK(cuDevicePrimaryCtxRetain(&ctx, 0));
  CHECK(cuCtxSetCurrent(ctx));
  char gpu[256];
  CHECK(cuDeviceGetName(gpu, sizeof(gpu), 0));
  bool dnn = access("/dnn/opt/rocm-7.2.1/lib/libMIOpen.so.1", R_OK) == 0;
  bool blas = access("/blas/opt/rocm-7.2.1/lib/librocblas.so.5", R_OK) == 0;
  printf("GPU=%s BLAS=%s DNN=%s\n", gpu, blas ? "present" : "absent",
         dnn ? "present" : "absent");
  void *lib = dlopen("libcudnn.so.9", RTLD_NOW);
  if (!lib) {
    fprintf(stderr, "%s\n", dlerror());
    return 4;
  }
  if (!blas || !dnn || !access("/aot", F_OK))
    return 5;
  LOAD(cudnnCreate, void **);
  LOAD(cudnnCreateTensorDescriptor, void **);
  LOAD(cudnnSetTensor4dDescriptor, void *, int, int, int, int, int, int);
  // cuDNN 9 forward algorithm record, Linux x86-64.
  struct Performance {
    int algorithm, status;
    float milliseconds;
    size_t workspace;
    int determinism, math, reserved[3];
  };
  LOAD(cudnnCreateFilterDescriptor, void **);
  LOAD(cudnnSetFilter4dDescriptor, void *, int, int, int, int, int, int);
  LOAD(cudnnCreateConvolutionDescriptor, void **);
  LOAD(cudnnSetConvolution2dDescriptor, void *, int, int, int, int, int, int,
       int, int);
  LOAD(cudnnGetConvolutionForwardAlgorithm_v7, void *, void *, void *, void *,
       void *, int, int *, Performance *);
  LOAD(cudnnConvolutionForward, void *, const void *, void *, const void *,
       void *, const void *, void *, int, void *, size_t, const void *, void *,
       void *);
  LOAD(cudnnDestroyConvolutionDescriptor, void *);
  LOAD(cudnnDestroyFilterDescriptor, void *);
  LOAD(cudnnDestroyTensorDescriptor, void *);
  LOAD(cudnnDestroy, void *);
  void *h, *desc, *filter, *conv;
  CHECK(cudnnCreate(&h));
  CHECK(cudnnCreateTensorDescriptor(&desc));
  CHECK(cudnnSetTensor4dDescriptor(desc, 0, 0, 1, 1, 2, 2)); // NCHW float
  CHECK(cudnnCreateFilterDescriptor(&filter));
  CHECK(cudnnSetFilter4dDescriptor(filter, 0, 0, 1, 1, 1, 1));
  CHECK(cudnnCreateConvolutionDescriptor(&conv));
  CHECK(cudnnSetConvolution2dDescriptor(conv, 0, 0, 1, 1, 1, 1, 1, 0));
  Performance perf{};
  int count = 0;
  CHECK(cudnnGetConvolutionForwardAlgorithm_v7(h, desc, filter, conv, desc, 1,
                                               &count, &perf));
  if (count != 1 || perf.status != 0)
    return 7;
  float data[4] = {1, 2, 3, 4}, weight = 11, result[4] = {};
  CUdeviceptr x, w, y, ws = 0;
  CHECK(cuMemAlloc(&x, sizeof(data)));
  CHECK(cuMemAlloc(&w, sizeof(weight)));
  CHECK(cuMemAlloc(&y, sizeof(result)));
  if (perf.workspace)
    CHECK(cuMemAlloc(&ws, perf.workspace));
  CHECK(cuMemcpyHtoD(x, data, sizeof(data)));
  CHECK(cuMemcpyHtoD(w, &weight, sizeof(weight)));
  CHECK(cuMemcpyHtoD(y, result, sizeof(result)));
  float one = 1, zero = 0;
  CHECK(cudnnConvolutionForward(h, &one, desc, (void *)x, filter, (void *)w,
                                conv, perf.algorithm, (void *)ws,
                                perf.workspace, &zero, desc, (void *)y));
  CHECK(cuCtxSynchronize());
  CHECK(cuMemcpyDtoH(result, y, sizeof(result)));
  for (int i = 0; i < 4; i++)
    if (result[i] != weight * data[i])
      return 6;
  CHECK(cuMemFree(x));
  CHECK(cuMemFree(w));
  CHECK(cuMemFree(y));
  if (ws)
    CHECK(cuMemFree(ws));
  CHECK(cudnnDestroyConvolutionDescriptor(conv));
  CHECK(cudnnDestroyFilterDescriptor(filter));
  CHECK(cudnnDestroyTensorDescriptor(desc));
  CHECK(cudnnDestroy(h));
  printf("cuDNN result=11,22,33,44\n");
}