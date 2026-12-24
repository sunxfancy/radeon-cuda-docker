// SPDX-License-Identifier: MPL-2.0
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <cstdint>
#define CHECK(expr) do { auto rc=(expr); if(rc){printf("FAIL %s %d\n",#expr,rc);return 1;} }while(0)
#define CALL(api,...) CHECK(((decltype(&api))dlsym(lib,#api))(__VA_ARGS__))
#define GET(api,sym) decltype(&sym) api=nullptr; \
    if(mode<0)api=(decltype(api))dlsym(lib,#sym); \
    else {void *p=nullptr;CUdriverProcAddressQueryResult status; \
        CALL(cuGetProcAddress_v2,#api,&p,12080,mode,&status); \
        if(status)return 2; api=(decltype(api))p;} \
    if(!api)return 3
int main(){
    auto lib=dlopen("libcuda.so.1",RTLD_NOW);
    if(!lib)return 4;
    CALL(cuInit,0);
    CUcontext ctx; CALL(cuDevicePrimaryCtxRetain,&ctx,0); CALL(cuCtxSetCurrent,ctx);
    CUstream stream; CALL(cuStreamCreate,&stream,CU_STREAM_NON_BLOCKING);
    CUdeviceptr a,b;
    CALL(cuMemAlloc_v2,&a,512); CALL(cuMemAlloc_v2,&b,512);
    unsigned char input[512],output[512],expected[512];
    for(int i=0;i<512;i++)input[i]=(i*5+13)%251;
    for(int mode=-1;mode<=2;mode++){
        GET(cuMemcpy2DAsync,cuMemcpy2DAsync_v2);
        GET(cuMemcpy3DAsync,cuMemcpy3DAsync_v2);
        GET(cuMemsetD2D8Async,cuMemsetD2D8Async);
        CUstream s=mode==0?nullptr:stream;
        CHECK(cuMemsetD2D8Async(b,32,0xa5,32,16,s));
        CHECK(cuMemsetD2D8Async(b+2,32,0x73,13,15,s));
        CUDA_MEMCPY2D u{};
        u.srcMemoryType=CU_MEMORYTYPE_HOST;u.srcHost=input;u.srcPitch=27;u.srcXInBytes=2;u.srcY=1;
        u.dstMemoryType=CU_MEMORYTYPE_DEVICE;u.dstDevice=a;u.dstPitch=24;u.dstXInBytes=1;
        u.WidthInBytes=20;u.Height=14;
        CHECK(cuMemcpy2DAsync(&u,s));
        CUDA_MEMCPY3D v{};
        v.srcMemoryType=CU_MEMORYTYPE_DEVICE;v.srcDevice=a;v.srcPitch=24;v.srcHeight=4;
        v.dstMemoryType=CU_MEMORYTYPE_DEVICE;v.dstDevice=b;v.dstPitch=32;v.dstHeight=5;
        v.srcXInBytes=4;v.dstXInBytes=6;v.srcZ=1;v.dstZ=1;v.srcY=1;v.dstY=2;
        v.WidthInBytes=11;v.Height=2;v.Depth=2;
        CHECK(cuMemcpy3DAsync(&v,s));
        v.dstPitch=16;
        if(cuMemcpy3DAsync(&v,s)!=CUDA_ERROR_INVALID_VALUE)return 5;
        v.dstPitch=32;v.dstZ=SIZE_MAX;
        if(cuMemcpy3DAsync(&v,s)!=CUDA_ERROR_INVALID_VALUE)return 6;
        if(cuMemsetD2D8Async(b,8,0,9,1,s)!=CUDA_ERROR_INVALID_VALUE)return 7;
        u={};u.srcMemoryType=CU_MEMORYTYPE_DEVICE;u.srcDevice=b;
        u.dstMemoryType=CU_MEMORYTYPE_HOST;u.dstHost=output;
        u.WidthInBytes=u.srcPitch=u.dstPitch=32;u.Height=16;
        CHECK(cuMemcpy2DAsync(&u,s));
        CALL(cuStreamSynchronize,s);
        memset(expected,0xa5,512);
        for(int y=0;y<15;y++)memset(expected+y*32+2,0x73,13);
        for(int z=0;z<2;z++)for(int y=0;y<2;y++)
            memcpy(expected+((z+1)*5+y+2)*32+6,input+((z+1)*4+y+2)*27+5,11);
        if(memcmp(expected,output,512))return 8;
        printf("PASS pitched memory mode=%d 512/512\n",mode);
    }
    CALL(cuMemFree_v2,a);CALL(cuMemFree_v2,b);CALL(cuStreamDestroy_v2,stream);
}
