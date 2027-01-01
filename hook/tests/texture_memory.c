// SPDX-License-Identifier: MPL-2.0
// Host-backed CUDA stubs exercise byte offsets and padded slices without a GPU.
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while(0)

int main(void) {
    struct cudaChannelFormatDesc f = {32, 0, 0, 0, cudaChannelFormatKindFloat};
    struct cudaExtent size = {5, 4, 3};
    cudaArray_t a;
    CHECK(cudaMalloc3DArray(&a, &f, size, cudaArrayLayered) == cudaSuccess);
    float input[2][3][7] = {0}, output[2][3][7] = {0};
    input[0][1][1] = 2;
    input[1][2][3] = 9;
    struct cudaMemcpy3DParms c = {0};
    c.srcPtr = (struct cudaPitchedPtr){input, 28, 28, 3};
    c.srcPos = (struct cudaPos){4, 1, 0};
    c.dstArray = a;
    c.dstPos = (struct cudaPos){2, 2, 1};
    c.extent = (struct cudaExtent){3, 2, 2};
    c.kind = cudaMemcpyHostToDevice;
    CHECK(cudaMemcpy3D(&c) == cudaSuccess);
    c.dstPos.z++;
    CHECK(cudaMemcpy3D(&c) == cudaErrorInvalidValue);
    c.dstPos.z--;
    c.dstPos.x++;
    CHECK(cudaMemcpy3D(&c) == cudaErrorInvalidValue);
    c.dstPos.x--;
    struct cudaMemcpy3DParms back = {0};
    back.srcArray = a;
    back.srcPos = c.dstPos;
    back.dstPos = c.srcPos;
    back.dstPtr = c.srcPtr;
    back.dstPtr.ptr = output;
    back.extent = c.extent;
    back.kind = cudaMemcpyDeviceToHost;
    CHECK(cudaMemcpy3D(&back) == cudaSuccess);
    CHECK(!memcmp(input, output, sizeof(input)));
    CHECK(cudaFreeArray(a) == cudaSuccess);
    CHECK(cudaFreeArray((cudaArray_t)(uintptr_t)1) == cudaErrorInvalidResourceHandle);

    // True volumes have a distinct texture layout from layered arrays.
    CHECK(cudaMalloc3DArray(&a, &f, size, 0) == cudaSuccess);
    struct cudaResourceDesc resource = {0};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = a;
    struct cudaTextureDesc cfg = {0};
    cfg.normalizedCoords = 1;
    cfg.filterMode = cudaFilterModeLinear;
    cfg.addressMode[0] = cudaAddressModeBorder;
    cfg.addressMode[1] = cudaAddressModeMirror;
    cfg.addressMode[2] = cudaAddressModeWrap;
    cudaTextureObject_t tex;
    CHECK(cudaCreateTextureObject(&tex, &resource, &cfg, NULL) == cudaSuccess);
    CHECK(cudaDestroyTextureObject(tex) == cudaSuccess);
    cfg.borderColor[0] = 1;
    CHECK(cudaCreateTextureObject(&tex, &resource, &cfg, NULL) == cudaErrorNotSupported);
    CHECK(cudaFreeArray(a) == cudaSuccess);
    CHECK(cudaMalloc3DArray(&a, &f, size, cudaArrayCubemap) == cudaErrorNotSupported);

    struct cudaPitchedPtr p;
    CHECK(cudaMalloc3D(&p, size) == cudaSuccess);
    CHECK(cudaMemset3D(p, 1, size) == cudaSuccess);
    CHECK(((char*)p.ptr)[11*p.pitch+4] == 1 && ((char*)p.ptr)[11*p.pitch+5] == 0);
    CHECK(cudaFree(p.ptr) == cudaSuccess);
    size.height = SIZE_MAX;
    CHECK(cudaMalloc3D(&p, size) == cudaErrorInvalidValue);
    return 0;
}
