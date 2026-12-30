// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#define __CUDA_API_VERSION_INTERNAL
#include <cuda.h>
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>
#include "redirect.h"

// x86-64 CUDA 12.8 ABI. Only adapt known ZLUDA constant 801 stubs.
// The legacy entry requires an explicit CU_STREAM_PER_THREAD for null PTDS.
__attribute__((visibility("hidden"))) int stub801(void *p){
#if defined(__x86_64__)
    Dl_info info={0};
    return p && dladdr(p,&info) && info.dli_fname && strstr(info.dli_fname,"libnvcuda.so")
        && !memcmp(p,"\xb8\x21\x03\x00\x00\xc3",6);
#else
    (void)p;
    return 0;
#endif
}
#define STREAM_API(native,stream,signature,args) \
    CUresult native##_ptsz signature { \
        void *p=dlsym(RTLD_NEXT,#native "_ptsz"); \
        if(stub801(p)){ \
            if(!(stream))stream=CU_STREAM_PER_THREAD; \
            p=dlsym(RTLD_NEXT,#native); \
        } \
        return p ? ((__typeof__(&native##_ptsz))p) args : CUDA_ERROR_NOT_SUPPORTED; \
    }
#define MAP(api,native,lo,hi) \
    if(version>=lo && version<hi && !strcmp(s,#api)){*p=(void*)native##_ptsz;return;}
CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig *config, CUfunction fn, void **params, void **extra){
    __typeof__(&cuLaunchKernelEx_ptsz) launch=dlsym(RTLD_NEXT,"cuLaunchKernelEx_ptsz");
    CUlaunchConfig local;
    if(stub801((void*)launch)){
        if(!config)return CUDA_ERROR_INVALID_VALUE;
        local=*config;
        if(!local.hStream)local.hStream=CU_STREAM_PER_THREAD;
        config=&local;
        launch=dlsym(RTLD_NEXT,"cuLaunchKernelEx");
    }
    return launch?launch(config,fn,params,extra):CUDA_ERROR_NOT_SUPPORTED;
}
// The audited provider repeats the low byte even for 32-bit elements.
CUresult cuMemsetD2D32Async_ptsz(CUdeviceptr dst, size_t pitch, unsigned value,
                                 size_t width, size_t height, CUstream stream){
    __typeof__(&cuMemsetD2D32Async_ptsz) orig=dlsym(RTLD_NEXT,"cuMemsetD2D32Async_ptsz");
    if(!stub801((void*)orig))
        return orig ? orig(dst,pitch,value,width,height,stream) : CUDA_ERROR_NOT_SUPPORTED;
    if(!stream)stream=CU_STREAM_PER_THREAD;
    if(!width || !height)return CUDA_SUCCESS;
    if(!dst || (dst & 3) || (pitch & 3) || width>pitch/4 ||
       width>(UINT64_MAX-dst)/4 || height-1>(UINT64_MAX-dst-width*4)/pitch)
        return CUDA_ERROR_INVALID_VALUE;
    __typeof__(&cuMemsetD32Async) fill=dlsym(RTLD_NEXT,"cuMemsetD32Async");
    if(!fill)return CUDA_ERROR_NOT_SUPPORTED;
    for(size_t y=0;y<height;++y){
        CUresult rc=fill(dst+y*pitch,value,width,stream);
        if(rc!=CUDA_SUCCESS)return rc;
    }
    return CUDA_SUCCESS;
}
#include <generated_streams.inc>
