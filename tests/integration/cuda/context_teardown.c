// SPDX-License-Identifier: MPL-2.0
// Linux ZLUDA regression for vosen/ZLUDA#718. Run as a standalone process.
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>

static void check_after_tls(void) {
    CUdevice device;
    CUresult result = cuCtxGetDevice(&device);
    fprintf(stderr, "cuCtxGetDevice during teardown returned %d\n", result);
    if (result != CUDA_ERROR_DEINITIALIZED)
        abort();
}

int main(void) {
    CUdevice device, current;
    CUcontext context;
    if (cuInit(0) != CUDA_SUCCESS ||
        cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS ||
        cuCtxSetCurrent(context) != CUDA_SUCCESS ||
        cuCtxGetDevice(&current) != CUDA_SUCCESS || current != device)
        return 1;
    // Keep a current context as in applications with static CUDA destructors.
    return atexit(check_after_tls) == 0 ? 0 : 1;
}
