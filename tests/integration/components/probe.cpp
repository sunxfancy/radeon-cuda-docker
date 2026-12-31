// SPDX-License-Identifier: MPL-2.0
#include <cstdio>
#include <cublas_v2.h>
#include <cuda.h>
#include <dlfcn.h>
#include <unistd.h>

#define CHECK(expr)                                                            \
  do {                                                                         \
    int result = (expr);                                                       \
    if (result) {                                                              \
      fprintf(stderr, "%s: %d\n", #expr, result);                              \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main() {
  CHECK(cuInit(0));
  CUcontext ctx;
  CHECK(cuDevicePrimaryCtxRetain(&ctx, 0));
  CHECK(cuCtxSetCurrent(ctx));
  char gpu[256];
  CHECK(cuDeviceGetName(gpu, sizeof(gpu), 0));
  bool blas = access("/blas/opt/rocm-7.2.1/lib/librocblas.so.5", R_OK) == 0;
  printf("GPU=%s BLAS=%s\n", gpu, blas ? "present" : "absent");
  if (access("/dnn", F_OK) == 0 || access("/aot", F_OK) == 0)
    return 2;
  CUdeviceptr data;
  CHECK(cuMemAlloc(&data, 3 * sizeof(float)));
  float values[] = {6, 7, 0};
  CHECK(cuMemcpyHtoD(data, values, sizeof(values)));
#ifdef BASE
  if (blas)
    return 3;
  CHECK(cuMemsetD32(data + 8, 0x42280000, 1));
#else
#ifdef DYNAMIC
  void *handle = dlopen("libcublas.so.12", RTLD_NOW);
  if (!handle) {
    fprintf(stderr, "%s\n", dlerror());
    return 4;
  }
  auto create = reinterpret_cast<decltype(&cublasCreate)>(
      dlsym(handle, "cublasCreate_v2"));
  auto gemm =
      reinterpret_cast<decltype(&cublasSgemm)>(dlsym(handle, "cublasSgemm_v2"));
  if (!create || !gemm)
    return 5;
#else
  auto create = cublasCreate;
  auto gemm = cublasSgemm;
#endif
  if (!blas)
    return 6;
  cublasHandle_t h;
  CHECK(create(&h));
  float one = 1, zero = 0;
  auto p = reinterpret_cast<float *>(data);
  CHECK(gemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1, &one, p, 1, p + 1, 1, &zero,
             p + 2, 1));
#endif
  CHECK(cuCtxSynchronize());
  CHECK(cuMemcpyDtoH(values, data, sizeof(values)));
  CHECK(cuMemFree(data));
  printf("result=%g\n", values[2]);
  return values[2] == 42 ? 0 : 7;
}
