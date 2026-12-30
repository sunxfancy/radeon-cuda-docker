// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#define __CUDA_API_VERSION_INTERNAL
#include <cuda.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include "redirect.h"
// Linear memory only. Validate both complete footprints before enqueueing
// the first row. Keep the original stream and never synchronize between rows.
struct side {
    CUmemorytype type;
    uintptr_t base;
    size_t pitch, height, x, y, z;
};
static CUresult prepare(struct side *a,size_t w,size_t h,size_t d){
    if(a->type!=CU_MEMORYTYPE_HOST && a->type!=CU_MEMORYTYPE_DEVICE)
        return CUDA_ERROR_NOT_SUPPORTED;
    if(!a->base || a->x>a->pitch || w>a->pitch-a->x ||
       (a->height && (a->y>a->height || h>a->height-a->y)) ||
       (!a->height && (a->z || d>1)))return CUDA_ERROR_INVALID_VALUE;
    size_t row, end;
    if(__builtin_add_overflow(a->z,d-1,&row) ||
       __builtin_mul_overflow(row,a->height,&row) ||
       __builtin_add_overflow(row,a->y,&row) ||
       __builtin_add_overflow(row,h-1,&row) ||
       __builtin_mul_overflow(row,a->pitch,&end) ||
       __builtin_add_overflow(end,a->base,&end) ||
       __builtin_add_overflow(end,a->x+w-1,&end))return CUDA_ERROR_INVALID_VALUE;
    a->base+=(a->z*a->height+a->y)*a->pitch+a->x;
    return CUDA_SUCCESS;
}
static CUresult rows(struct side a,struct side b,size_t w,size_t h,size_t d,CUstream s){
    if(!w || !h || !d)return CUDA_SUCCESS;
    CUresult rc=prepare(&a,w,h,d);
    if(rc)return rc;
    rc=prepare(&b,w,h,d);
    if(rc)return rc;
    if(a.type==CU_MEMORYTYPE_HOST && b.type==CU_MEMORYTYPE_HOST)
        return CUDA_ERROR_NOT_SUPPORTED;
    __typeof__(&cuMemcpyHtoDAsync_v2) hd=dlsym(RTLD_NEXT,"cuMemcpyHtoDAsync_v2");
    __typeof__(&cuMemcpyDtoHAsync_v2) dh=dlsym(RTLD_NEXT,"cuMemcpyDtoHAsync_v2");
    __typeof__(&cuMemcpyDtoDAsync_v2) dd=dlsym(RTLD_NEXT,"cuMemcpyDtoDAsync_v2");
    if(!hd || !dh || !dd)return CUDA_ERROR_NOT_SUPPORTED;
    for(size_t z=0;z<d;++z)for(size_t y=0;y<h;++y){
        uintptr_t src=a.base+(z*a.height+y)*a.pitch;
        uintptr_t dst=b.base+(z*b.height+y)*b.pitch;
        if(a.type==CU_MEMORYTYPE_HOST)rc=hd(dst,(const void*)src,w,s);
        else if(b.type==CU_MEMORYTYPE_HOST)rc=dh((void*)dst,src,w,s);
        else rc=dd(dst,src,w,s);
        if(rc)return rc;
    }
    return CUDA_SUCCESS;
}
#define SIDE(k,H,Z) (struct side){p->k##MemoryType, \
    p->k##MemoryType==CU_MEMORYTYPE_HOST?(uintptr_t)p->k##Host:p->k##Device, \
    p->k##Pitch,H,p->k##XInBytes,p->k##Y,Z}
static CUresult copy2(const CUDA_MEMCPY2D *p,CUstream s){
    if(!p)return CUDA_ERROR_INVALID_VALUE;
    return rows(SIDE(src,0,0),SIDE(dst,0,0),p->WidthInBytes,p->Height,1,s);
}
static CUresult copy3(const CUDA_MEMCPY3D *p,CUstream s){
    if(!p || p->srcLOD || p->dstLOD || p->reserved0 || p->reserved1)
        return CUDA_ERROR_INVALID_VALUE;
    return rows(SIDE(src,p->srcHeight,p->srcZ),SIDE(dst,p->dstHeight,p->dstZ),
                p->WidthInBytes,p->Height,p->Depth,s);
}
#undef SIDE
static CUresult fill8(CUdeviceptr dst,size_t pitch,unsigned char v,size_t w,size_t h,CUstream s){
    if(!w || !h)return CUDA_SUCCESS;
    struct side a={CU_MEMORYTYPE_DEVICE,dst,pitch,h,0,0,0};
    CUresult rc=prepare(&a,w,h,1);
    if(rc)return rc;
    __typeof__(&cuMemsetD8Async) fill=dlsym(RTLD_NEXT,"cuMemsetD8Async");
    if(!fill)return CUDA_ERROR_NOT_SUPPORTED;
    for(size_t y=0;y<h;y++){
        rc=fill(dst+y*pitch,v,w,s);
        if(rc)return rc;
    }
    return CUDA_SUCCESS;
}
// Only replace constant stubs in the audited provider. A null per-thread
// stream must not silently become the legacy default stream.
#define ADAPT(sym,signature,args,call,allowed) \
    CUresult sym signature { \
        __typeof__(&sym) orig=dlsym(RTLD_NEXT,#sym); \
        if(!orig)return CUDA_ERROR_NOT_SUPPORTED; \
        if(!(allowed) || !stub801((void*)orig))return orig args; \
        return call; \
    }
#define COPY(sym,T,helper) \
    ADAPT(sym,(const T *p,CUstream s),(p,s),helper(p,s),1) \
    ADAPT(sym##_ptsz,(const T *p,CUstream s),(p,s),helper(p,s),(uintptr_t)s>2)
COPY(cuMemcpy2DAsync_v2,CUDA_MEMCPY2D,copy2)
COPY(cuMemcpy3DAsync_v2,CUDA_MEMCPY3D,copy3)
#define FILL_ARGS CUdeviceptr dst,size_t pitch,unsigned char v,size_t w,size_t h
ADAPT(cuMemsetD2D8Async,(FILL_ARGS,CUstream s),(dst,pitch,v,w,h,s),fill8(dst,pitch,v,w,h,s),1)
ADAPT(cuMemsetD2D8Async_ptsz,(FILL_ARGS,CUstream s),(dst,pitch,v,w,h,s),fill8(dst,pitch,v,w,h,s),(uintptr_t)s>2)
#undef FILL_ARGS
#undef COPY
#undef ADAPT

static int linear_pitch(void){
    const char *enable=getenv("RCD_LINEAR_PITCH");
    return enable && !strcmp(enable,"1");
}
CUresult cuMemAllocPitch_v2(CUdeviceptr *dst,size_t *pitch,size_t width,size_t height,unsigned elem){
    if(!linear_pitch()){
        __typeof__(&cuMemAllocPitch_v2) native=dlsym(RTLD_NEXT,"cuMemAllocPitch_v2");
        return native?native(dst,pitch,width,height,elem):CUDA_ERROR_NOT_SUPPORTED;
    }
    if(!dst || !pitch || !width || !height || width>SIZE_MAX-511 ||
       (elem!=4 && elem!=8 && elem!=16))return CUDA_ERROR_INVALID_VALUE;
    size_t stride=(width+511)&~(size_t)511;
    if(height>SIZE_MAX/stride)return CUDA_ERROR_INVALID_VALUE;
    __typeof__(&cuMemAlloc_v2) alloc=dlsym(RTLD_NEXT,"cuMemAlloc_v2");
    if(!alloc)return CUDA_ERROR_NOT_SUPPORTED;
    CUresult rc=alloc(dst,stride*height);
    if(rc==CUDA_SUCCESS)*pitch=stride;
    return rc;
}
void pitch_redirect(const char *name,void **p,int version,uint64_t flags){
    if(p && *p && version>=3020 && version<=12080 && !flags &&
       !strcmp(name,"cuMemAllocPitch") && linear_pitch()){
        *p=(void*)cuMemAllocPitch_v2;
        return;
    }
    if(!p || version<3020 || version>12080 || flags>2 ||
       (flags==2 && version<7000) || !stub801(*p))return;
#define ROUTE(api,sym) if(!strcmp(name,#api))*p=flags==2?(void*)sym##_ptsz:(void*)sym
    ROUTE(cuMemcpy2DAsync,cuMemcpy2DAsync_v2);
    ROUTE(cuMemcpy3DAsync,cuMemcpy3DAsync_v2);
    ROUTE(cuMemsetD2D8Async,cuMemsetD2D8Async);
#undef ROUTE
}
